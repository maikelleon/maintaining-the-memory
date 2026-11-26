"""
Design-sensitivity analysis: how much do the conclusions depend on the
judgment calls in defense.py? The task is held fixed (piecewise rule, rho=0.2,
20 trials) and one choice is varied at a time.

  (1) design choices, under near-duplicate poison:
        baseline       : median consensus, net-coverage guard, consensus_k=5,
                         tau=0.05*range
        mean           : mean consensus instead of median
        consensus_k=10 : larger flagging neighborhood
        tau=0.03       : tighter correctness tolerance
        tau=0.08       : looser correctness tolerance
  (2) guard rules, under random and under near-duplicate poison: the layer
      without a guard and every rule in defense.GUARD_RULES.

Reports detection / FPR / undefended and defended competence loss for each.
The guard rule was chosen on separate development runs (run_guard_select.py);
part (2) shows the candidates on the seeds of the reported experiments.
"""
from __future__ import annotations
import json, os
import numpy as np
from experiment import Config, one_trial, _ci95
from defense import DefenseConfig, GUARD_RULES

RHO, T = 0.2, 20


def run(cfg, dcfg, strategy):
    acc = {k: [] for k in ["detection", "fpr", "degr_undef", "degr_def"]}
    for t in range(T):
        r = one_trial(cfg, RHO, strategy, dcfg, cfg.N, seed=5000 + t)
        for k in acc:
            acc[k].append(r[k])
    return {k: {"mean": m, "ci": h} for k, (m, h) in
            ((k, _ci95(v)) for k, v in acc.items())}


def show(name, res):
    def c(k): return f"{res[k]['mean']:6.3f}+/-{res[k]['ci']:.3f}"
    print(f"{name:40s} {c('detection'):>16s} {c('fpr'):>16s} "
          f"{c('degr_undef'):>16s} {c('degr_def'):>16s}")


HEAD = (f"{'variant':40s} {'detection':>16s} {'FPR':>16s} "
        f"{'dk_undef':>16s} {'dk_def':>16s}")
base_cfg = Config()
results = {"design": {}, "guard": {}}

# ---- (1) design choices ------------------------------------------------------
variants = [
    ("baseline (median, net coverage, k=5, tau=.05)", base_cfg, DefenseConfig()),
    ("mean consensus",            base_cfg, DefenseConfig(consensus_stat="mean")),
    ("consensus_k=10",            base_cfg, DefenseConfig(consensus_k=10)),
    ("tau=0.03",                  Config(tau_frac=0.03), DefenseConfig()),
    ("tau=0.08",                  Config(tau_frac=0.08), DefenseConfig()),
]
print("=== DESIGN CHOICES (near-duplicate poison, rho=0.2) ===")
print(HEAD)
for name, cfg, dcfg in variants:
    results["design"][name] = run(cfg, dcfg, "near_duplicate")
    show(name, results["design"][name])

# ---- (2) guard rules ---------------------------------------------------------
rules = [("no guard", DefenseConfig(use_CPG=False))]
rules += [(rule, DefenseConfig(guard=rule)) for rule in GUARD_RULES]
for strategy in ["random", "near_duplicate"]:
    print(f"\n=== GUARD RULES ({strategy} poison, rho=0.2) ===")
    print(HEAD)
    results["guard"][strategy] = {}
    for name, dcfg in rules:
        results["guard"][strategy][name] = run(base_cfg, dcfg, strategy)
        show(name, results["guard"][strategy][name])

with open(os.path.join(os.path.dirname(__file__), "results_design.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nwritten results_design.json")
