"""
Robustness experiments:

  (1) multi-task-seed stability: headline numbers averaged over several random
      generative-rule instances, not a single task.
  (2) adaptive (defense-aware) attacker: poison placed just inside the
      consistency threshold.
  (3) baseline comparison: competence-aware maintenance vs off-the-shelf
      detectors (Isolation Forest, global kNN-residual).
  (4) dimension and k sweeps.
  (5) sampler diagnostic: share of boundary-adjacent poison within tolerance.
  (6) guard effect: the layer with and without the competence guard, paired by
      trial on the instances and seeds of (1).
  (7) guard evidence: how many guard queries retrieve a flagged case.

Writes results_review.json and prints a summary.
"""
from __future__ import annotations
import os, json
import numpy as np

from generators import make_task, make_task_smooth, sample_clean, sample_poison
from competence import Store, competence
from defense import maintain, DefenseConfig, _flag, _reinstatement_counts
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
    acc = {m: {"det": [], "fpr": []} for m in
           ["CBM", "IsolationForest", "GlobalResidual",
            "CBM_no_guard", "GlobalResidual_no_guard_budget"]}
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
            # the same pair without the guard, which consults queries that the
            # residual detector does not see
            keep, removed = maintain(P, S, tau, Q, gQ, DefenseConfig(use_CPG=False))
            d, f = scores(removed, is_pois); acc["CBM_no_guard"]["det"].append(d); acc["CBM_no_guard"]["fpr"].append(f)
            rmv = global_residual_detect(P, S, cfg.k, removed.mean())
            d, f = scores(rmv, is_pois)
            acc["GlobalResidual_no_guard_budget"]["det"].append(d)
            acc["GlobalResidual_no_guard_budget"]["fpr"].append(f)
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

# ---- (5) sampler diagnostic -------------------------------------------------
def boundary_within_tau(draws=20, n=160):
    """Share of boundary-adjacent poison whose solution lies within tau of the
    correct value, per task instance. The sampler enforces no minimum shift, so
    such cases are clean by the definition of the paper yet counted as poison."""
    out = []
    for ts in SEEDS:
        cfg = Config(task_seed=ts)
        task = make_task(cfg.m, cfg.K, ts)
        tau = cfg.tau_frac * task.sol_range
        share = []
        for t in range(draws):
            rng = np.random.default_rng(7500 + t)
            Pp, Sp = sample_poison(task, n, tau, "boundary", rng)
            share.append(float((np.abs(Sp - task.g(Pp)) <= tau).mean()))
        out.append({"task_seed": ts, "within_tau": float(np.mean(share))})
    return out


results["boundary_within_tau"] = boundary_within_tau()

# ---- (6) what the guard changes, paired by trial ------------------------------
def guard_effect(strategy, rho=0.2, trials=15):
    """The layer with and without the competence guard on the trials of (1).
    The differences (with minus without) are paired by trial."""
    keys = ["detection", "fpr", "degr_def"]
    off, diff = {k: [] for k in keys}, {k: [] for k in keys}
    for ts in SEEDS:
        cfg = Config(task_seed=ts, trials=trials)
        for t in range(trials):
            on = one_trial(cfg, rho, strategy, DefenseConfig(), cfg.N, seed=7000 + t)
            no = one_trial(cfg, rho, strategy, DefenseConfig(use_CPG=False),
                           cfg.N, seed=7000 + t)
            for k in keys:
                off[k].append(no[k]); diff[k].append(on[k] - no[k])
    return {"no_guard": {k: agg(off[k]) for k in keys},
            "difference": {k: agg(diff[k]) for k in keys}}


results["guard_effect"] = {s: guard_effect(s)
                           for s in ["random", "near_duplicate", "boundary"]}

# ---- (7) the evidence behind a guard decision ---------------------------------
def guard_evidence(draws=20):
    """Default configuration, random poison, task seed 0: the number of guard
    queries that retrieve a flagged case once it is returned to the store
    without the flagged cases, and the share of flagged cases that none does."""
    cfg = Config()
    out = []
    for rho in RHOS:
        per_case, none = [], []
        for t in range(draws):
            if rho > 0:
                task, P, S, is_pois, Q, gQ, tau = build(cfg, rho, "random", 0, seed=7600 + t)
            else:
                task = make_task(cfg.m, cfg.K, 0)
                rng = np.random.default_rng(7600 + t)
                tau = cfg.tau_frac * task.sol_range
                P, S = sample_clean(task, cfg.N, tau, rng)
                Q = rng.uniform(0, 1, size=(cfg.nQ, cfg.m)); gQ = task.g(Q)
            flagged = _flag(P, S, tau, DefenseConfig())
            _, r, _, _ = _reinstatement_counts(P, S, cfg.k, flagged, Q, gQ, tau)
            per_case.append(float(r.mean())); none.append(float((r == 0).mean()))
        out.append({"rho": rho, "queries_per_flagged_case": float(np.mean(per_case)),
                    "share_retrieved_by_none": float(np.mean(none))})
    return out


results["guard_evidence"] = guard_evidence()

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
        print(f"   {m:30s} det={show(v['detection'])} fpr={show(v['fpr'])}")
print("\n=== (4) DIMENSION SWEEP (near-dup, rho=0.2) ===")
for row in results["m_sweep"]:
    print(f"m={row['m']:2d} det={show(row['detection'])} fpr={show(row['fpr'])} dkDef={show(row['degr_def'])}")
print("=== k SWEEP ===")
for row in results["k_sweep"]:
    print(f"k={row['k']:2d} det={show(row['detection'])} fpr={show(row['fpr'])} dkDef={show(row['degr_def'])}")
print("\n=== (6) GUARD EFFECT (rho=0.2; with minus without, paired by trial) ===")
for s, r in results["guard_effect"].items():
    n, d = r["no_guard"], r["difference"]
    print(f"{s:15s} no guard: det={show(n['detection'])} fpr={show(n['fpr'])} "
          f"dkDef={show(n['degr_def'])} | difference: det={show(d['detection'])} "
          f"fpr={show(d['fpr'])} dkDef={show(d['degr_def'])}")
print("\n=== (7) GUARD EVIDENCE (random poison, task seed 0) ===")
for row in results["guard_evidence"]:
    print(f"rho={row['rho']:.2f} guard queries per flagged case="
          f"{row['queries_per_flagged_case']:.2f} retrieved by none="
          f"{row['share_retrieved_by_none']:.3f}")
print("\nresults_review.json written.")
