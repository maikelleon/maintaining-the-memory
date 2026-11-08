"""
Design-sensitivity analysis: how much do the conclusions depend on the
judgment calls in defense.py? We hold the task fixed (piecewise, near-duplicate
poison, rho=0.2, 20 trials) and vary one design choice at a time:

  baseline      : median consensus, guard delta>=0, consensus_k=5, tau=0.05*range
  mean          : mean consensus instead of median
  strict guard  : remove only if delta>0 (ties kept)
  consensus_k=10: larger flagging neighborhood
  tau=0.03      : tighter correctness tolerance
  tau=0.08      : looser correctness tolerance

Reports detection / FPR / undefended & defended competence loss for each.
"""
from __future__ import annotations
import json, os
import numpy as np
from experiment import Config, one_trial, _ci95
from defense import DefenseConfig

RHO, STRAT, T = 0.2, "near_duplicate", 20


def run(cfg, dcfg):
    acc = {k: [] for k in ["detection", "fpr", "degr_undef", "degr_def"]}
    for t in range(T):
        r = one_trial(cfg, RHO, STRAT, dcfg, cfg.N, seed=5000 + t)
        for k in acc:
            acc[k].append(r[k])
    return {k: _ci95(v) for k, v in acc.items()}


base_cfg = Config()
variants = [
    ("baseline (median, >=0, k=5, tau=.05)", base_cfg, DefenseConfig()),
    ("mean consensus",            base_cfg, DefenseConfig(consensus_stat="mean")),
    ("strict guard (delta>0)",    base_cfg, DefenseConfig(guard_strict=True)),
    ("consensus_k=10",            base_cfg, DefenseConfig(consensus_k=10)),
    ("tau=0.03",                  Config(tau_frac=0.03), DefenseConfig()),
    ("tau=0.08",                  Config(tau_frac=0.08), DefenseConfig()),
]

results = {}
print(f"{'variant':40s} {'detection':>16s} {'FPR':>16s} "
      f"{'dk_undef':>16s} {'dk_def':>16s}")
for name, cfg, dcfg in variants:
    res = run(cfg, dcfg)
    results[name] = {k: {"mean": m, "ci": h} for k, (m, h) in res.items()}
    def c(k): m, h = res[k]; return f"{m:6.3f}+/-{h:.3f}"
    print(f"{name:40s} {c('detection'):>16s} {c('fpr'):>16s} "
          f"{c('degr_undef'):>16s} {c('degr_def'):>16s}")

with open(os.path.join(os.path.dirname(__file__), "results_design.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nwritten results_design.json")
