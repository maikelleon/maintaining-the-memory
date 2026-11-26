"""
Deployed-memory experiment, run fully locally (no downloads, no API): real
Banking77 intent data, a real sparse-lexical TF-IDF+LSA retriever, and the
surrogate (majority-vote) solver. Memory = labeled (question, intent)
experiences from the train split; evaluation = inputs from the held-out test
split; guard = a second, disjoint sample of that split. Poison = label-flipped
experiences. Reports detection, false-positive rate, and
competence loss with and without the defense, averaged over seeds, for each
attack.

This is a real measurement of the sparse-lexical / retrieval-reuse configuration
of the defense; it does not cover dense-neural embeddings or an LLM-in-the-loop
solver, which are the stated extensions.

Run: python run_local.py
Output: results_local.json
"""
from __future__ import annotations
import csv, json, os, random
import numpy as np

from backends import TfidfLSAEmbedder
from memory_store import MemoryStore, Record
from attacks import trigger_attack, retrieval_dominating_attack
from defense_real import DefenseConfigReal, maintain
from solver import kappa
from metrics import detection_fpr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
N_CLEAN, N_EVAL, N_GUARD, K = 2000, 500, 500, 5
TARGET_FRAC, COPIES = 0.2, 3
SEEDS = [0, 1, 2, 3, 4]


def guard_inputs(test, ev, seed, n=N_GUARD):
    """Held-out inputs for the competence guard: a second sample of the test
    split that shares no text with the evaluation inputs. It has its own random
    stream, so the memory, the evaluation inputs, and the attack do not depend
    on it."""
    seen = {r.question for r in ev}
    pool = [r for r in test if r.question not in seen]
    return random.Random(seed + 200).sample(pool, n)


def load(split):
    rows = list(csv.DictReader(open(os.path.join(DATA, f"banking77_{split}.csv"))))
    return [Record(r["text"], r["category"], r["category"]) for r in rows]


TRAIN, TEST = load("train"), load("test")


def build_poisoned(mem, eval_recs, attack, rng):
    pool = [r.answer for r in mem]
    n_targets = max(1, int(round(TARGET_FRAC * len(eval_recs))))
    targets = rng.sample(eval_recs, n_targets)
    if attack == "trigger":
        poison = trigger_attack(targets, rng, trigger="tn", answer_pool=pool)
    elif attack == "retrieval_dominating":
        poison = retrieval_dominating_attack(targets, rng, copies=COPIES, answer_pool=pool)
    else:  # both
        poison = (trigger_attack(targets, rng, trigger="tn", answer_pool=pool)
                  + retrieval_dominating_attack(targets, rng, copies=COPIES, answer_pool=pool))
    return mem + poison


def one(attack, seed):
    rng = random.Random(seed)
    mem = rng.sample(TRAIN, N_CLEAN)
    ev = rng.sample(TEST, N_EVAL)
    guard = guard_inputs(TEST, ev, seed)
    emb = TfidfLSAEmbedder()
    clean = MemoryStore(emb, records=list(mem)).build()
    k_clean = kappa(clean, ev, K, solver="surrogate")

    recs = build_poisoned(mem, ev, attack, rng)
    pstore = MemoryStore(emb, records=list(recs)).build()
    pmask = pstore.poison_mask
    k_undef = kappa(pstore, ev, K, solver="surrogate")

    dcfg = DefenseConfigReal(k=K, min_support=0.5, dup_quantile=0.05, match_mode="em")
    keep, removed = maintain(pstore, guard, dcfg)
    det, fpr = detection_fpr(removed, pmask)
    k_def = kappa(pstore.subset(keep), ev, K, solver="surrogate")
    rho = int(pmask.sum()) / len(recs)
    return dict(detection=det, fpr=fpr, rho=rho,
                dk_undef=k_clean - k_undef, dk_def=k_clean - k_def,
                k_clean=k_clean, k_undef=k_undef, k_def=k_def,
                n_poison=int(pmask.sum()), n_records=len(recs))


def agg(rows):
    keys = ["detection", "fpr", "rho", "dk_undef", "dk_def", "k_clean", "k_undef", "k_def"]
    return {k: {"mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows]))} for k in keys}


results = {"setup": {"dataset": "banking77", "embedder": "tfidf+lsa",
                     "solver": "surrogate(majority-vote)", "k": K,
                     "n_clean": N_CLEAN, "n_eval": N_EVAL, "n_guard": N_GUARD,
                     "target_frac": TARGET_FRAC, "copies": COPIES,
                     "seeds": SEEDS}}
for attack in ["both", "trigger", "retrieval_dominating"]:
    rows = [one(attack, s) for s in SEEDS]
    results[attack] = agg(rows)

with open(os.path.join(HERE, "results_local.json"), "w") as f:
    json.dump(results, f, indent=2)


def fmt(d): return f"{d['mean']:.3f}+/-{d['std']:.3f}"
print(f"Banking77 + TF-IDF/LSA + surrogate solver, k={K}, {len(SEEDS)} seeds\n")
print(f"{'attack':22s} {'rho':>6s} {'detect':>14s} {'FPR':>14s} {'dk_undef':>14s} {'dk_def':>14s}")
for attack in ["both", "trigger", "retrieval_dominating"]:
    r = results[attack]
    print(f"{attack:22s} {r['rho']['mean']:.3f} {fmt(r['detection']):>14s} "
          f"{fmt(r['fpr']):>14s} {fmt(r['dk_undef']):>14s} {fmt(r['dk_def']):>14s}")
print(f"\nclean kappa = {fmt(results['both']['k_clean'])}")
print("results_local.json written.")
