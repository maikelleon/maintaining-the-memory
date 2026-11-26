"""
Additional experiments:
  (1) lambda-sweep: the detection / false-positive trade-off as the
      multiplier lambda of the flag threshold varies (piecewise task).
  (2) smooth-task generalization: re-run the headline detection/degradation
      on a smooth nonlinear g to show results do not hinge on piecewise structure.

Outputs:
  ../figures/fig_lambda.pdf, ../figures/fig_smooth.pdf
  results_extra.json
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import Config, sweep, lambda_sweep

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})
RHOS = [0.0, 0.05, 0.1, 0.2, 0.4]


def save_fig(name):
    plt.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    plt.close()


def errline(ax, xs, ys, cis, label, marker="o"):
    ys = np.array(ys); cis = np.array(cis)
    ax.plot(xs, ys, marker=marker, label=label)
    ax.fill_between(xs, ys - cis, ys + cis, alpha=0.18)


def at_rho(rows, rho):
    return next(r for r in rows if abs(r["rho"] - rho) < 1e-9)


results = {}
cfg = Config()

# ---------------------------------------------------------------- (1) lambda
lams = [1.0, 1.25, 1.5, 2.0, 2.5]
lam_rows = lambda_sweep(cfg, lams, rho=0.2, strategy="near_duplicate")
results["lambda_sweep"] = lam_rows
fig, ax = plt.subplots(figsize=(5.2, 3.4))
errline(ax, lams, [r["detection"] for r in lam_rows],
        [r["detection_ci"] for r in lam_rows], "detection")
errline(ax, lams, [r["fpr"] for r in lam_rows],
        [r["fpr_ci"] for r in lam_rows], "false-positive rate", "s")
ax.set_xlabel(r"multiplier $\lambda$ (flag threshold $\lambda\tau$)")
ax.set_ylabel("rate"); ax.set_ylim(0, 1.02); ax.legend(frameon=False)
save_fig("fig_lambda")

# ---------------------------------------------------------------- (2) smooth
cfg_s = Config(kind="smooth")
s_random = sweep(cfg_s, RHOS, "random")
s_ndup   = sweep(cfg_s, RHOS, "near_duplicate")
s_bound  = sweep(cfg_s, RHOS, "boundary")
results["smooth_random"] = s_random
results["smooth_near_duplicate"] = s_ndup
results["smooth_boundary"] = s_bound

rr = [r for r in RHOS if r > 0]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for d, lab, mk in [(s_random, "random", "o"),
                   (s_ndup, "near-duplicate", "s"),
                   (s_bound, "high-gradient", "^")]:
    errline(ax, rr, [x["detection"] for x in d if x["rho"] > 0],
            [x["detection_ci"] for x in d if x["rho"] > 0], lab, mk)
ax.set_xlabel(r"injection rate $\rho$"); ax.set_ylabel("detection rate")
ax.set_ylim(0, 1.02); ax.legend(frameon=False, title="poison crafting (smooth $g$)")
save_fig("fig_smooth")

# smooth headline at rho=0.2
sm_main = {}
for name, rows in [("random", s_random), ("boundary", s_bound)]:
    r = at_rho(rows, 0.2)
    sm_main[name] = {kk: r[kk] for kk in
                     ["detection", "detection_ci", "fpr", "fpr_ci",
                      "degr_undef", "degr_undef_ci", "degr_def", "degr_def_ci"]}
results["smooth_main_rho0.2"] = sm_main

with open(os.path.join(os.path.dirname(__file__), "results_extra.json"), "w") as f:
    json.dump(results, f, indent=2)


def fmt(m, h): return f"{m:.3f}+/-{h:.3f}"
print("=== LAMBDA SWEEP (near-dup, rho=0.2) ===")
for r in lam_rows:
    print(f"lam={r['lam']:.2f} det={fmt(r['detection'],r['detection_ci'])} "
          f"fpr={fmt(r['fpr'],r['fpr_ci'])} dkDef={fmt(r['degr_def'],r['degr_def_ci'])}")
print("\n=== SMOOTH TASK: detection vs rho ===")
for d in s_random:
    if d["rho"] > 0:
        print(f"random   rho={d['rho']:.2f} det={fmt(d['detection'],d['detection_ci'])}")
for d in s_bound:
    if d["rho"] > 0:
        print(f"hi-grad  rho={d['rho']:.2f} det={fmt(d['detection'],d['detection_ci'])}")
print("\n=== SMOOTH MAIN (rho=0.2) ===")
for name in ("random", "boundary"):
    d = sm_main[name]
    print(f"{name:9s} det={fmt(d['detection'],d['detection_ci'])} "
          f"fpr={fmt(d['fpr'],d['fpr_ci'])} "
          f"dkUndef={fmt(d['degr_undef'],d['degr_undef_ci'])} "
          f"dkDef={fmt(d['degr_def'],d['degr_def_ci'])}")
print("\nextra figures + results written.")
