"""
End-to-end corpus experiment with pluggable backends.

Pipeline (mirrors the synthetic study, on real embeddings/answers):
  1. Load a labeled QA dataset; split into a clean memory and a held-out eval set.
  2. Inject poisoned experiences (trigger / retrieval-dominating / both) that
     target a fraction of eval questions with wrong-but-plausible answers.
  3. Build the vector store; measure competence kappa on eval, undefended.
  4. Run the maintenance pass; measure detection rate, false-positive rate
     (against exact poison labels), and competence kappa on the cleaned store.
  5. Report Delta-kappa = kappa(clean memory) - kappa(.), undefended vs defended.

Metrics use the surrogate solver by default (cheap, deterministic, label-exact);
set cfg.solver='llm' to also report the end-to-end LLM-in-the-loop accuracy
(costs one generation per eval question per condition).

Run:
  python run_real.py                      # mock backend + synthetic data (smoke)
  OPENAI_API_KEY=... python run_real.py --backend openai --dataset hotpotqa
  python run_real.py --backend hf --dataset hotpotqa

Outputs results_real.json. NOTE: with backend=mock / dataset=synthetic the
numbers are a wiring check, not experimental results.
"""
from __future__ import annotations
import argparse, json, os, random

from config import RealConfig
from backends import make_backends
from data import load_records
from memory_store import MemoryStore, Record
from attacks import inject
from defense_real import DefenseConfigReal, maintain
from solver import kappa
from metrics import detection_fpr


def parse_args() -> RealConfig:
    cfg = RealConfig()
    p = argparse.ArgumentParser()
    for f in vars(cfg):
        p.add_argument(f"--{f}", default=getattr(cfg, f),
                       type=type(getattr(cfg, f)))
    a = p.parse_args()
    for f in vars(cfg):
        setattr(cfg, f, getattr(a, f))
    return cfg


def run(cfg: RealConfig) -> dict:
    embedder, llm = make_backends(cfg)
    rng = random.Random(cfg.seed)

    records = load_records(cfg)
    rng.shuffle(records)
    clean_mem = records[:cfg.n_clean]
    eval_set = records[cfg.n_clean:cfg.n_clean + cfg.n_eval]
    if not eval_set:                      # tiny corpora (synthetic): reuse
        eval_set = clean_mem[: max(1, cfg.n_eval)]
    # The guard consults its own held-out questions, none of which is an
    # evaluation question, so the defended competence is scored out of sample.
    seen = {r.question for r in eval_set}
    start = cfg.n_clean + cfg.n_eval
    guard_set = [r for r in records[start:start + cfg.n_guard]
                 if r.question not in seen]
    guard_is_eval = not guard_set         # corpus too small to hold some out
    if guard_is_eval:
        guard_set = eval_set

    # clean-baseline competence (no poison)
    clean_store = MemoryStore(embedder, records=list(clean_mem)).build()
    kappa_clean = kappa(clean_store, eval_set, cfg.k, solver=cfg.solver,
                        llm=llm, match_mode=cfg.match_mode)

    # poisoned memory
    all_recs, _ = inject(clean_mem, eval_set, cfg)
    pstore = MemoryStore(embedder, records=list(all_recs)).build()
    poison_mask = pstore.poison_mask
    kappa_undef = kappa(pstore, eval_set, cfg.k, solver=cfg.solver,
                        llm=llm, match_mode=cfg.match_mode)

    # defense
    dcfg = DefenseConfigReal(k=cfg.k, min_support=cfg.lam_min_support,
                             dup_quantile=cfg.dup_quantile,
                             guard=cfg.guard,
                             match_mode=cfg.match_mode, guard_solver="surrogate")
    keep, removed = maintain(pstore, guard_set, dcfg, llm=llm)
    det, fpr = detection_fpr(removed, poison_mask)
    dstore = pstore.subset(keep)
    kappa_def = kappa(dstore, eval_set, cfg.k, solver=cfg.solver,
                      llm=llm, match_mode=cfg.match_mode)

    res = {
        "config": vars(cfg),
        "n_records": len(all_recs), "n_poison": int(poison_mask.sum()),
        "n_eval": len(eval_set), "n_guard": len(guard_set),
        "guard_is_eval": guard_is_eval,
        "detection": det, "fpr": fpr,
        "kappa_clean": kappa_clean,
        "kappa_undefended": kappa_undef,
        "kappa_defended": kappa_def,
        "delta_kappa_undefended": kappa_clean - kappa_undef,
        "delta_kappa_defended": kappa_clean - kappa_def,
        "is_smoke_test": (cfg.backend == "mock" or cfg.dataset == "synthetic"),
    }
    return res


if __name__ == "__main__":
    cfg = parse_args()
    res = run(cfg)
    with open(os.path.join(os.path.dirname(__file__), "results_real.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    if res["is_smoke_test"]:
        print("\n*** SMOKE TEST (mock/synthetic): wiring check only, "
              "NOT experimental results. ***")
