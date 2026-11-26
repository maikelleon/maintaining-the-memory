"""
Selection of the guard rule on development runs (text corpora), and the
ranking of the candidates over all development settings.

The candidates are the layer without a guard and every rule in
defense_real.GUARD_RULES. They are compared on Banking77 and AG News with five
further seeds (10-14, other samples of the same corpora than the reported
seeds 0-4), for the three attacks, with a single pass and with the iterative
pass. The criterion is the held-out competence loss, averaged over the
poisoned cells of a pass.

The script then reads ../results_guard_select.json (written by
../run_guard_select.py) and ranks the candidates by loss in each of the four
development settings: piecewise rule, smooth rule, corpora with a single pass,
corpora with the iterative pass. The rule with the best mean rank is the
default of both harnesses.

Run ../run_guard_select.py first. Writes results_guard_select.json.
"""
from __future__ import annotations
import csv, json, os, random
import numpy as np

from backends import TfidfLSAEmbedder
from memory_store import MemoryStore, Record
from attacks import trigger_attack, retrieval_dominating_attack
from defense_real import DefenseConfigReal, GUARD_RULES, maintain
from solver import kappa
from metrics import detection_fpr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
N_CLEAN, N_EVAL, N_GUARD, K = 2000, 500, 500, 5
TARGET_FRAC, COPIES, SEEDS = 0.2, 3, [10, 11, 12, 13, 14]
CANDIDATES = ["no guard"] + list(GUARD_RULES)
BASE = dict(k=K, min_support=0.5, dup_quantile=0.05, match_mode="em")
PASSES = {"single": dict(),
          "iterative": dict(dedup_consensus=True, dedup_sim=0.9, iters=3)}
ATTACKS = ["none", "trigger", "retrieval_dominating", "both"]


def guard_inputs(test, ev, seed, n=N_GUARD):
    seen = {r.question for r in ev}
    pool = [r for r in test if r.question not in seen]
    return random.Random(seed + 200).sample(pool, n)


def load(dataset):
    if dataset == "banking77":
        tr = [(r["text"], r["category"]) for r in
              csv.DictReader(open(os.path.join(DATA, "banking77_train.csv")))]
        te = [(r["text"], r["category"]) for r in
              csv.DictReader(open(os.path.join(DATA, "banking77_test.csv")))]
    else:
        def rd(f):
            out = []
            for row in csv.reader(open(os.path.join(DATA, f))):
                if len(row) >= 3:
                    out.append((row[1] + " " + row[2], row[0]))
            return out
        tr, te = rd("agnews_train.csv"), rd("agnews_test.csv")
    mk = lambda L: [Record(t, a, a) for t, a in L]
    return mk(tr), mk(te)


def poisoned(mem, ev, attack, rng):
    pool = [r.answer for r in mem]
    targets = rng.sample(ev, max(1, int(round(TARGET_FRAC * len(ev)))))
    if attack == "trigger":
        p = trigger_attack(targets, rng, trigger="tn", answer_pool=pool)
    elif attack == "retrieval_dominating":
        p = retrieval_dominating_attack(targets, rng, copies=COPIES, answer_pool=pool)
    else:
        p = (trigger_attack(targets, rng, trigger="tn", answer_pool=pool)
             + retrieval_dominating_attack(targets, rng, copies=COPIES, answer_pool=pool))
    return mem + p


def defense(name, pass_kw):
    kw = dict(use_CPG=False) if name == "no guard" else dict(guard=name)
    return DefenseConfigReal(**BASE, **pass_kw, **kw)


rows = {}
for ds in ["banking77", "agnews"]:
    tr, te = load(ds)
    for seed in SEEDS:
        rng = random.Random(seed)
        mem = rng.sample(tr, N_CLEAN)
        ev = rng.sample(te, N_EVAL)
        guard = guard_inputs(te, ev, seed)
        emb = TfidfLSAEmbedder()
        clean = MemoryStore(emb, records=list(mem)).build()
        kc = kappa(clean, ev, K, solver="surrogate")
        for attack in ATTACKS:
            if attack == "none":
                pstore = clean
            else:
                recs = poisoned(mem, ev, attack, random.Random(seed + 100))
                pstore = MemoryStore(emb, records=list(recs)).build()
            pmask = pstore.poison_mask
            for pname, pkw in PASSES.items():
                for name in CANDIDATES:
                    keep, removed = maintain(pstore, guard, defense(name, pkw))
                    det, fpr = detection_fpr(removed, pmask)
                    kd = kappa(pstore.subset(keep), ev, K, solver="surrogate")
                    rows.setdefault((pname, ds, attack, name), []).append(
                        (det, fpr, kc - kd))
        print(f"{ds} seed {seed} done", flush=True)

results = {"protocol": {"seeds": SEEDS, "candidates": CANDIDATES,
                        "attacks": ATTACKS, "passes": list(PASSES)}}
for pname in PASSES:
    results[pname] = {"cells": {}, "summary": {}}
    for (p, ds, attack, name), v in rows.items():
        if p != pname:
            continue
        a = np.array(v).mean(axis=0)
        results[pname]["cells"].setdefault(f"{ds}|{attack}", {})[name] = {
            "detection": float(a[0]) if attack != "none" else None,
            "fpr": float(a[1]), "dk_def": float(a[2])}
    print(f"\n=== corpora, {pname} pass: means over the cells "
          f"(detection and loss over the poisoned cells) ===")
    for name in CANDIDATES:
        cells = results[pname]["cells"]
        pois = [c[name] for key, c in cells.items() if not key.endswith("|none")]
        s = {"detection": float(np.mean([v["detection"] for v in pois])),
             "fpr": float(np.mean([c[name]["fpr"] for c in cells.values()])),
             "loss": float(np.mean([v["dk_def"] for v in pois]))}
        results[pname]["summary"][name] = s
        print(f"  {name:15s} detection={s['detection']:.3f} FPR={s['fpr']:.3f} "
              f"loss={s['loss']:+.4f}")

# ---- ranking over the four development settings -------------------------------
syn_path = os.path.join(os.path.dirname(HERE), "results_guard_select.json")
if os.path.exists(syn_path):
    syn = json.load(open(syn_path))
    settings = {"piecewise rule": syn["piecewise"]["summary"],
                "smooth rule": syn["smooth"]["summary"],
                "corpora, single pass": results["single"]["summary"],
                "corpora, iterative pass": results["iterative"]["summary"]}
    ranks = {name: [] for name in CANDIDATES}
    for summary in settings.values():
        order = sorted(CANDIDATES, key=lambda n: summary[n]["loss"])
        for name in CANDIDATES:
            ranks[name].append(order.index(name) + 1)
    ranking = sorted(CANDIDATES, key=lambda n: np.mean(ranks[n]))
    results["ranking"] = {
        "settings": list(settings),
        "ranks": {n: ranks[n] for n in ranking},
        "mean_rank": {n: float(np.mean(ranks[n])) for n in ranking},
        "selected": ranking[0]}
    print("\n=== rank by held-out loss in each setting (1 = lowest loss) ===")
    print("  " + " | ".join(settings))
    for name in ranking:
        print(f"  {name:15s} {ranks[name]}  mean rank {np.mean(ranks[name]):.2f}")
    print(f"\nselected: {ranking[0]}")
else:
    print("\n../results_guard_select.json not found: run ../run_guard_select.py "
          "first to rank the candidates over all settings.")

with open(os.path.join(HERE, "results_guard_select.json"), "w") as f:
    json.dump(results, f, indent=2)
print("results_guard_select.json written.")
