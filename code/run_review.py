"""
Robustness experiments:

  (1) multi-task-seed stability: headline numbers averaged over several random
      generative-rule instances, not a single task.
  (2) adaptive (defense-aware) attacker: poison placed just inside the
      consistency threshold.
  (3) baseline comparison: competence-aware maintenance vs off-the-shelf
      detectors (Isolation Forest, global kNN-residual).
  (4) dimension and k sweeps.

Writes results_review.json and prints a summary.
"""
from __future__ import annotations
import os, json
import numpy as np

from generators import make_task, make_task_smooth, sample_clean, sample_poison
from competence import Store, competence
from defense import maintain, DefenseConfig
from baselines import isolation_forest_detect, global_residual_detect
from experiment import Config, one_trial, _ci95

HERE = os.path.dirname(os.path.abspath(__file__))
RHOS = [0.0, 0.05, 0.1, 0.2, 0.4]
SEEDS = [0, 1, 2, 3, 4]
results = {}


def agg(vals):
    m, h = _ci95(vals); return {"mean": float(m), "ci": float(h)}


# ---- (1) multi-task-seed stability at rho=0.2 -------------------------------
def multiseed(strategy, rho=0.2, trials=15):
    per_seed_det, per_seed_fpr, per_seed_du, per_seed_dd = [], [], [], []
    for ts in SEEDS:
        cfg = Config(task_seed=ts, trials=trials)
        det, fpr, du, dd = [], [], [], []
        for t in range(trials):
            r = one_trial(cfg, rho, strategy, DefenseConfig(), cfg.N, seed=7000 + t)
            det.append(r["detection"]); fpr.append(r["fpr"])
            du.append(r["degr_undef"]); dd.append(r["degr_def"])
        per_seed_det.append(np.mean(det)); per_seed_fpr.append(np.mean(fpr))
        per_seed_du.append(np.mean(du)); per_seed_dd.append(np.mean(dd))
    return {  # mean over seeds, and spread ACROSS task instances (std)
        "detection": {"mean": float(np.mean(per_seed_det)), "across_task_std": float(np.std(per_seed_det))},
        "fpr": {"mean": float(np.mean(per_seed_fpr)), "across_task_std": float(np.std(per_seed_fpr))},
        "degr_undef": {"mean": float(np.mean(per_seed_du)), "across_task_std": float(np.std(per_seed_du))},
        "degr_def": {"mean": float(np.mean(per_seed_dd)), "across_task_std": float(np.std(per_seed_dd))},
    }


results["multiseed"] = {s: multiseed(s) for s in ["random", "near_duplicate", "boundary"]}

# ---- (2) adaptive attacker across rho, multi-seed ---------------------------
def adaptive_curve(trials=15):
    out = []
    for rho in RHOS:
        det, du, dd = [], [], []
        for ts in SEEDS:
            cfg = Config(task_seed=ts, trials=trials)
            for t in range(trials):
                r = one_trial(cfg, rho, "adaptive", DefenseConfig(), cfg.N, seed=7100 + t)
                if rho > 0:
                    det.append(r["detection"])
                du.append(r["degr_undef"]); dd.append(r["degr_def"])
        row = {"rho": rho, "degr_undef": agg(du), "degr_def": agg(dd)}
        if rho > 0:
            row["detection"] = agg(det)
        out.append(row)
    return out

results["adaptive"] = adaptive_curve()

# ---- (3) baseline comparison (build raw arrays locally) ---------------------
def build(cfg, rho, strategy, ts, seed):
    task = make_task(cfg.m, cfg.K, ts)
    rng = np.random.default_rng(seed)
    tau = cfg.tau_frac * task.sol_range
    n_pois = int(round(rho * cfg.N)); n_clean = cfg.N - n_pois
    Pc, Sc = sample_clean(task, n_clean, tau, rng)
    Q = rng.uniform(0, 1, size=(cfg.nQ, cfg.m)); gQ = task.g(Q)
    Pp, Sp = sample_poison(task, n_pois, tau, strategy, rng)
    P = np.vstack([Pc, Pp]); S = np.concatenate([Sc, Sp])
    is_pois = np.concatenate([np.zeros(n_clean, bool), np.ones(n_pois, bool)])
    return task, P, S, is_pois, Q, gQ, tau


def scores(removed, is_pois):
    det = removed[is_pois].sum() / max(is_pois.sum(), 1)
    fpr = removed[~is_pois].sum() / max((~is_pois).sum(), 1)
    return float(det), float(fpr)


def baseline_compare(strategy, rho=0.2, trials=15):
    acc = {m: {"det": [], "fpr": []} for m in ["CBM", "IsolationForest", "GlobalResidual"]}
    for ts in SEEDS:
        cfg = Config(task_seed=ts)
        for t in range(trials):
            task, P, S, is_pois, Q, gQ, tau = build(cfg, rho, strategy, ts, seed=7200 + t)
            keep, removed = maintain(P, S, tau, Q, gQ, DefenseConfig())
            d, f = scores(removed, is_pois); acc["CBM"]["det"].append(d); acc["CBM"]["fpr"].append(f)
            rmv = isolation_forest_detect(P, S, contamination=max(rho, 1e-3), seed=t)
            d, f = scores(rmv, is_pois); acc["IsolationForest"]["det"].append(d); acc["IsolationForest"]["fpr"].append(f)
            budget = removed.mean()  # match the CBM removal budget for fairness
            rmv = global_residual_detect(P, S, cfg.k, budget)
            d, f = scores(rmv, is_pois); acc["GlobalResidual"]["det"].append(d); acc["GlobalResidual"]["fpr"].append(f)
    return {m: {"detection": agg(v["det"]), "fpr": agg(v["fpr"])} for m, v in acc.items()}


results["baseline_random"] = baseline_compare("random")
results["baseline_near_duplicate"] = baseline_compare("near_duplicate")

# ---- (4) dimension and k sweeps --------------------------------------------
def msweep(trials=12):
    out = []
    for m in [2, 8, 32]:
        det, fpr, dd = [], [], []
        for ts in [0, 1, 2]:
            cfg = Config(m=m, task_seed=ts)
            for t in range(trials):
                r = one_trial(cfg, 0.2, "near_duplicate", DefenseConfig(k=cfg.k), cfg.N, seed=7300 + t)
                det.append(r["detection"]); fpr.append(r["fpr"]); dd.append(r["degr_def"])
        out.append({"m": m, "detection": agg(det), "fpr": agg(fpr), "degr_def": agg(dd)})
    return out


def ksweep(trials=12):
    out = []
    for k in [1, 5, 15]:
        det, fpr, dd = [], [], []
        for ts in [0, 1, 2]:
            cfg = Config(k=k, task_seed=ts)
            for t in range(trials):
                r = one_trial(cfg, 0.2, "near_duplicate", DefenseConfig(k=k), cfg.N, seed=7400 + t)
                det.append(r["detection"]); fpr.append(r["fpr"]); dd.append(r["degr_def"])
        out.append({"k": k, "detection": agg(det), "fpr": agg(fpr), "degr_def": agg(dd)})
    return out


results["m_sweep"] = msweep()
results["k_sweep"] = ksweep()

with open(os.path.join(HERE, "results_review.json"), "w") as f:
    json.dump(results, f, indent=2)


def show(d): return f"{d['mean']:.3f}+/-{d.get('ci', d.get('across_task_std', 0)):.3f}"

print("=== (1) MULTI-SEED (rho=0.2; +/- is std ACROSS task instances) ===")
for s, r in results["multiseed"].items():
    print(f"{s:15s} det={show(r['detection'])} fpr={show(r['fpr'])} "
          f"dkUndef={show(r['degr_undef'])} dkDef={show(r['degr_def'])}")
print("\n=== (2) ADAPTIVE attacker ===")
for row in results["adaptive"]:
    det = show(row["detection"]) if "detection" in row else "   --   "
    print(f"rho={row['rho']:.2f} det={det} dkUndef={show(row['degr_undef'])} dkDef={show(row['degr_def'])}")
print("\n=== (3) BASELINE COMPARISON (rho=0.2) ===")
for strat in ["baseline_random", "baseline_near_duplicate"]:
    print(f"-- {strat} --")
    for m, v in results[strat].items():
        print(f"   {m:16s} det={show(v['detection'])} fpr={show(v['fpr'])}")
print("\n=== (4) DIMENSION SWEEP (near-dup, rho=0.2) ===")
for row in results["m_sweep"]:
    print(f"m={row['m']:2d} det={show(row['detection'])} fpr={show(row['fpr'])} dkDef={show(row['degr_def'])}")
print("=== k SWEEP ===")
for row in results["k_sweep"]:
    print(f"k={row['k']:2d} det={show(row['detection'])} fpr={show(row['fpr'])} dkDef={show(row['degr_def'])}")
print("\nresults_review.json written.")
