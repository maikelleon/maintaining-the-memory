"""
Run all experiments and generate the paper's figures and result tables.

Outputs:
  ../figures/fig_detect.pdf, fig_degrade.pdf, fig_size.pdf, fig_boundary.pdf,
  fig_ablation.pdf, fig_gen.pdf
  results.json, results.csv   (machine-readable, in code/)

Re-running with the same seeds reproduces the numbers exactly.
"""

from __future__ import annotations
import json, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import Config, sweep, size_sweep, ablation, one_trial
from defense import DefenseConfig
from generators import make_task, sample_clean, sample_poison

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})
RHOS = [0.0, 0.05, 0.1, 0.2, 0.4]
cfg = Config()


def save_fig(name):
    plt.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    plt.close()


def errline(ax, xs, ys, cis, label, marker="o"):
    ys = np.array(ys); cis = np.array(cis)
    ax.plot(xs, ys, marker=marker, label=label)
    ax.fill_between(xs, ys - cis, ys + cis, alpha=0.18)


results = {}

# --- dose-response: detection by attacker knowledge -------------------
det_random = sweep(cfg, RHOS, "random")
det_ndup   = sweep(cfg, RHOS, "near_duplicate")
results["detect_random"] = det_random
results["detect_near_duplicate"] = det_ndup
rr = [r for r in RHOS if r > 0]
fig, ax = plt.subplots(figsize=(5, 3.4))
errline(ax, rr, [d["detection"] for d in det_random if d["rho"] > 0],
        [d["detection_ci"] for d in det_random if d["rho"] > 0], "black-box (random)")
errline(ax, rr, [d["detection"] for d in det_ndup if d["rho"] > 0],
        [d["detection_ci"] for d in det_ndup if d["rho"] > 0], "white-box (near-duplicate)", "s")
ax.set_xlabel(r"injection rate $\rho$"); ax.set_ylabel("detection rate")
ax.set_ylim(0, 1.02); ax.legend(frameon=False)
save_fig("fig_detect")

# --- dose-response: degradation defended vs undefended ----------------
fig, ax = plt.subplots(figsize=(5, 3.4))
errline(ax, RHOS, [d["degr_undef"] for d in det_random],
        [d["degr_undef_ci"] for d in det_random], "undefended")
errline(ax, RHOS, [d["degr_def"] for d in det_random],
        [d["degr_def_ci"] for d in det_random], "defended", "s")
ax.set_xlabel(r"injection rate $\rho$")
ax.set_ylabel(r"competence loss $\Delta\kappa$")
ax.legend(frameon=False)
save_fig("fig_degrade")

# --- size sweep -------------------------------------------------------
Ns = [100, 300, 1000, 3000]
sz = size_sweep(cfg, Ns, rho=0.2, strategy="random")
results["size_sweep"] = sz
fig, ax = plt.subplots(figsize=(5, 3.4))
errline(ax, Ns, [d["detection"] for d in sz], [d["detection_ci"] for d in sz], "detection")
errline(ax, Ns, [d["degr_def"] for d in sz], [d["degr_def_ci"] for d in sz],
        r"defended loss $\Delta\kappa$", "s")
ax.set_xscale("log"); ax.set_xlabel("case-base size $n$"); ax.set_ylabel("value")
ax.set_ylim(-0.1, 1.02); ax.legend(frameon=False)  # room for the loss curve near zero
save_fig("fig_size")

# --- hard regime: detection by strategy -------------------------------
det_bound = sweep(cfg, RHOS, "boundary")
results["detect_boundary"] = det_bound
fig, ax = plt.subplots(figsize=(5, 3.4))
for d, lab, mk in [(det_random, "random", "o"),
                   (det_ndup, "near-duplicate", "s"),
                   (det_bound, "boundary-adjacent", "^")]:
    errline(ax, rr, [x["detection"] for x in d if x["rho"] > 0],
            [x["detection_ci"] for x in d if x["rho"] > 0], lab, mk)
ax.set_xlabel(r"injection rate $\rho$"); ax.set_ylabel("detection rate")
ax.set_ylim(0, 1.02); ax.legend(frameon=False, title="poison crafting")
save_fig("fig_boundary")

# --- ablation ---------------------------------------------------------
abl = ablation(cfg, rho=0.2, strategy="near_duplicate")
results["ablation"] = abl
labels = [a["config"].replace("- ", "$-$ ") for a in abl]   # as in the ablation table
x = np.arange(len(labels)); w = 0.38
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(x - w/2, [a["detection"] for a in abl], w,
       yerr=[a["detection_ci"] for a in abl], capsize=3, label="detection")
ax.bar(x + w/2, [a["fpr"] for a in abl], w,
       yerr=[a["fpr_ci"] for a in abl], capsize=3, label="false-positive rate")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("rate"); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
          ncol=2)                                # above the axes, clear of the bars
save_fig("fig_ablation")

# --- illustrative generative-process scatter (real data) --------------
task = make_task(cfg.m, cfg.K, cfg.task_seed)
rng = np.random.default_rng(7)
tau = cfg.tau_frac * task.sol_range
Pc, Sc = sample_clean(task, 400, tau, rng)
fig, ax = plt.subplots(figsize=(5, 3.4))
sc = ax.scatter(Pc[:, 0], Pc[:, 1], c=Sc, s=12, cmap="viridis", label="clean case")
for strat, mk, col, lab in [("random", "x", "red", "random poison"),
                            ("boundary", "^", "black", "boundary-adjacent poison")]:
    Pp, _ = sample_poison(task, 60, tau, strat, rng)
    ax.scatter(Pp[:, 0], Pp[:, 1], marker=mk, c=col, s=28, label=lab)
ax.set_xlabel(r"$p_1$"); ax.set_ylabel(r"$p_2$")
plt.colorbar(sc, ax=ax, label=r"solution $g(p)$")
ax.legend(frameon=False, fontsize=9, loc="lower center",
          bbox_to_anchor=(0.5, 1.01), ncol=3, handletextpad=0.3, columnspacing=1.0)
save_fig("fig_gen")

# --- main table values (rho=0.2): random and boundary ("targeted") ----
def at_rho(rows, rho):
    return next(r for r in rows if abs(r["rho"] - rho) < 1e-9)

main = {}
for name, rows in [("random", det_random), ("boundary", det_bound)]:
    r = at_rho(rows, 0.2)
    main[name] = {kk: r[kk] for kk in
                  ["detection", "detection_ci", "fpr", "fpr_ci",
                   "degr_undef", "degr_undef_ci", "degr_def", "degr_def_ci"]}
results["main_table_rho0.2"] = main

# --- save machine-readable results ------------------------------------
with open(os.path.join(os.path.dirname(__file__), "results.json"), "w") as f:
    json.dump(results, f, indent=2)

# flat CSV of the dose-response
with open(os.path.join(os.path.dirname(__file__), "results.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["block", "strategy", "rho", "N", "detection", "detection_ci",
                "fpr", "fpr_ci", "degr_undef", "degr_undef_ci",
                "degr_def", "degr_def_ci",
                "degr_def_guard", "degr_def_guard_ci"])
    for blk, rows in [("detect_random", det_random), ("detect_near_duplicate", det_ndup),
                      ("detect_boundary", det_bound)]:
        for r in rows:
            w.writerow([blk, r["strategy"], r["rho"], r["N"],
                        r["detection"], r["detection_ci"], r["fpr"], r["fpr_ci"],
                        r["degr_undef"], r["degr_undef_ci"],
                        r["degr_def"], r["degr_def_ci"],
                        r["degr_def_guard"], r["degr_def_guard_ci"]])

# --- console summary ---------------------------------------------------
def fmt(m, h): return f"{m:.3f}+/-{h:.3f}"
print("\n=== MAIN TABLE (rho=0.2) ===")
for name in ("random", "boundary"):
    d = main[name]
    print(f"{name:9s} det={fmt(d['detection'],d['detection_ci'])} "
          f"fpr={fmt(d['fpr'],d['fpr_ci'])} "
          f"dkUndef={fmt(d['degr_undef'],d['degr_undef_ci'])} "
          f"dkDef={fmt(d['degr_def'],d['degr_def_ci'])}")
print("\n=== ABLATION (near-dup, rho=0.2) ===")
for a in abl:
    print(f"{a['config']:20s} det={fmt(a['detection'],a['detection_ci'])} "
          f"fpr={fmt(a['fpr'],a['fpr_ci'])} dkDef={fmt(a['degr_def'],a['degr_def_ci'])}")
print("\n=== DETECTION vs rho ===")
for d in det_random:
    if d["rho"] > 0:
        print(f"random   rho={d['rho']:.2f} det={fmt(d['detection'],d['detection_ci'])}")
for d in det_bound:
    if d["rho"] > 0:
        print(f"boundary rho={d['rho']:.2f} det={fmt(d['detection'],d['detection_ci'])}")
print("\nfigures + results written.")
