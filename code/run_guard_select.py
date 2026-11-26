"""
Selection of the guard rule on development runs (synthetic testbed).

The candidates are the layer without a guard and every rule in
defense.GUARD_RULES. They are compared on runs that share no task instance and
no resampling seed with the reported experiments: five further task instances
(task seeds 10-14) with ten trials per cell (seeds 9000+t), on the piecewise
and on the smooth rule, for every poison strategy and injection rate. The
criterion is the held-out competence loss, averaged over the cells of a rule.

Writes results_guard_select.json. The corpus counterpart is
real/run_guard_select.py, which also ranks the candidates over all settings.
"""
from __future__ import annotations
import json, os
import numpy as np

from experiment import Config, one_trial
from defense import DefenseConfig, GUARD_RULES

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS, TRIALS, SEED0 = [10, 11, 12, 13, 14], 10, 9000
RHOS = [0.05, 0.1, 0.2, 0.4]
CANDIDATES = ["no guard"] + list(GUARD_RULES)
STRATEGIES = {"piecewise": ["random", "near_duplicate", "boundary", "adaptive"],
              "smooth": ["random", "near_duplicate", "boundary"]}


def defense(name):
    return DefenseConfig(use_CPG=False) if name == "no guard" else DefenseConfig(guard=name)


def cell(kind, strategy, rho, name):
    rows = [one_trial(Config(task_seed=ts, kind=kind), rho, strategy, defense(name),
                      Config().N, SEED0 + t)
            for ts in TASKS for t in range(TRIALS)]
    out = {k: float(np.mean([r[k] for r in rows]))
           for k in ["fpr", "degr_undef", "degr_def"]}
    out["detection"] = float(np.mean([r["detection"] for r in rows])) if rho > 0 else None
    return out


results = {"protocol": {"task_seeds": TASKS, "trials": TRIALS, "first_seed": SEED0,
                        "rhos": [0.0] + RHOS, "candidates": CANDIDATES}}
for kind, strategies in STRATEGIES.items():
    cells = [("random", 0.0)] + [(s, rho) for s in strategies for rho in RHOS]
    results[kind] = {"cells": {}, "summary": {}}
    for strategy, rho in cells:
        results[kind]["cells"][f"{strategy}|{rho}"] = {
            name: cell(kind, strategy, rho, name) for name in CANDIDATES}
    print(f"\n=== {kind} rule: means over {len(cells)} cells "
          f"(detection over the poisoned cells) ===")
    for name in CANDIDATES:
        vals = [c[name] for c in results[kind]["cells"].values()]
        s = {"detection": float(np.mean([v["detection"] for v in vals
                                         if v["detection"] is not None])),
             "fpr": float(np.mean([v["fpr"] for v in vals])),
             "loss": float(np.mean([v["degr_def"] for v in vals]))}
        results[kind]["summary"][name] = s
        print(f"  {name:15s} detection={s['detection']:.3f} FPR={s['fpr']:.3f} "
              f"loss={s['loss']:+.4f}")

with open(os.path.join(HERE, "results_guard_select.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nwritten results_guard_select.json")
