"""
Evaluate the two refinements of the maintenance pass (vote collapsing in the
consensus test, and iteration) against the single pass, on two corpora, to show
that any gain generalizes rather than overfitting one corpus. Their settings
(dedup_sim=0.9, iters=3) are fixed defaults derived from the flooding failure
mode, not tuned per dataset.

  Banking77 : customer-question intent memory (77 classes).
  AG News   : news-topic memory (4 classes).

Reports detection / FPR / Delta-kappa for the single pass ("baseline") and the
iterative pass with vote collapsing ("improved (both)") across attacks, each
also without the guard, plus a per-component ablation. Surrogate
(majority-vote) solver, TF-IDF+LSA retriever. Writes results_defense.json.

The guard (CPG) consults its own held-out inputs, disjoint from the
evaluation inputs on which competence is scored and at which the attacks are
aimed, so the defended competence is an out-of-sample estimate.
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
TARGET_FRAC, COPIES, SEEDS = 0.2, 3, [0, 1, 2, 3, 4]


def guard_inputs(test, ev, seed, n=N_GUARD):
    """Held-out inputs for the guard: a second sample of the test
    split that shares no text with the evaluation inputs. It has its own random
    stream, so the memory, the evaluation inputs, and the attack do not depend
    on it."""
    seen = {r.question for r in ev}
    pool = [r for r in test if r.question not in seen]
    return random.Random(seed + 200).sample(pool, n)


def load(dataset):
    if dataset == "banking77":
        tr = [(r["text"], r["category"]) for r in
              csv.DictReader(open(os.path.join(DATA, "banking77_train.csv")))]
        te = [(r["text"], r["category"]) for r in
              csv.DictReader(open(os.path.join(DATA, "banking77_test.csv")))]
    elif dataset == "agnews":
        def rd(f):
            out = []
            for row in csv.reader(open(os.path.join(DATA, f))):
                if len(row) >= 3:
                    out.append((row[1] + " " + row[2], row[0]))
            return out
        tr, te = rd("agnews_train.csv"), rd("agnews_test.csv")
    else:
        raise ValueError(dataset)
    mk = lambda L: [Record(t, a, a) for t, a in L]
    return mk(tr), mk(te)


def poisoned(mem, ev, attack, rng):
    pool = [r.answer for r in mem]
    n_t = max(1, int(round(TARGET_FRAC * len(ev))))
    targets = rng.sample(ev, n_t)
    if attack == "trigger":
        p = trigger_attack(targets, rng, trigger="tn", answer_pool=pool)
    elif attack == "retrieval_dominating":
        p = retrieval_dominating_attack(targets, rng, copies=COPIES, answer_pool=pool)
    else:
        p = (trigger_attack(targets, rng, trigger="tn", answer_pool=pool)
             + retrieval_dominating_attack(targets, rng, copies=COPIES, answer_pool=pool))
    return mem + p


BASE = dict(k=K, min_support=0.5, dup_quantile=0.05, match_mode="em")
VARIANTS = {
    "baseline":        DefenseConfigReal(**BASE),
    "+dedup":          DefenseConfigReal(**BASE, dedup_consensus=True, dedup_sim=0.9),
    "+iter":           DefenseConfigReal(**BASE, iters=3),
    "improved (both)": DefenseConfigReal(**BASE, dedup_consensus=True, dedup_sim=0.9, iters=3),
}
# the same two passes without the guard, to show what it does
NO_GUARD = {
    "baseline, no guard": DefenseConfigReal(**BASE, use_CPG=False),
    "improved, no guard": DefenseConfigReal(**BASE, dedup_consensus=True, dedup_sim=0.9,
                                            iters=3, use_CPG=False),
}

# cache stores per (dataset, seed) so variants are compared on identical data
def trial(dataset, attack, variant_cfg, seed, _cache={}):
    key = (dataset, seed, attack)
    if key not in _cache:
        tr, te = load(dataset)
        rng = random.Random(seed)
        mem = rng.sample(tr, N_CLEAN)
        ev = rng.sample(te, N_EVAL)
        guard = guard_inputs(te, ev, seed)
        emb = TfidfLSAEmbedder()
        clean = MemoryStore(emb, records=list(mem)).build()
        kc = kappa(clean, ev, K, solver="surrogate")
        recs = poisoned(mem, ev, attack, random.Random(seed + 100))
        pstore = MemoryStore(emb, records=list(recs)).build()
        _cache[key] = (emb, ev, guard, pstore, pstore.poison_mask, kc,
                       kappa(pstore, ev, K, solver="surrogate"))
    emb, ev, guard, pstore, pmask, kc, ku = _cache[key]
    keep, removed = maintain(pstore, guard, variant_cfg)
    det, fpr = detection_fpr(removed, pmask)
    kd = kappa(pstore.subset(keep), ev, K, solver="surrogate")
    return dict(detection=det, fpr=fpr, dk_undef=kc - ku, dk_def=kc - kd,
                k_clean=kc, rho=int(pmask.sum()) / len(pstore.records))


def agg(rows, keys):
    return {k: (float(np.mean([r[k] for r in rows])),
                float(np.std([r[k] for r in rows]))) for k in keys}


KEYS = ["detection", "fpr", "dk_undef", "dk_def", "rho", "k_clean"]
out = {}

print("=== MAIN: baseline vs improved, both datasets ===")
for ds in ["banking77", "agnews"]:
    out[ds] = {}
    for attack in ["trigger", "retrieval_dominating", "both"]:
        out[ds][attack] = {}
        print(f"\n[{ds} / {attack}]   (clean kappa, rho shown once)")
        for vname, vcfg in [("baseline", VARIANTS["baseline"]),
                            ("improved (both)", VARIANTS["improved (both)"]),
                            *NO_GUARD.items()]:
            rows = [trial(ds, attack, vcfg, s) for s in SEEDS]
            a = agg(rows, KEYS)
            out[ds][attack][vname] = {k: {"mean": a[k][0], "std": a[k][1]} for k in KEYS}
            print(f"  {vname:18s} det={a['detection'][0]:.3f}+/-{a['detection'][1]:.3f} "
                  f"fpr={a['fpr'][0]:.3f} dk_undef={a['dk_undef'][0]:.3f} "
                  f"dk_def={a['dk_def'][0]:.3f}  (kc={a['k_clean'][0]:.2f} rho={a['rho'][0]:.2f})")

print("\n=== ABLATION: Banking77 / retrieval_dominating ===")
out["ablation"] = {}
for vname, cfg in VARIANTS.items():
    rows = [trial("banking77", "retrieval_dominating", cfg, s) for s in SEEDS]
    a = agg(rows, KEYS)
    out["ablation"][vname] = {k: {"mean": a[k][0], "std": a[k][1]} for k in KEYS}
    print(f"  {vname:16s} det={a['detection'][0]:.3f} fpr={a['fpr'][0]:.3f} "
          f"dk_undef={a['dk_undef'][0]:.3f} dk_def={a['dk_def'][0]:.3f}")

json.dump(out, open(os.path.join(HERE, "results_defense.json"), "w"), indent=2)
print("\nresults_defense.json written.")
