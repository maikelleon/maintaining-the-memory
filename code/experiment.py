"""
Experiment harness. Produces the dose-response, size, hard-regime, and ablation
results, each as mean +/- 95% CI over independent trials.

Definitions used throughout:
  rho            fraction of the (fixed-size) store that is poison
  kappa_clean    competence of the clean-only store
  kappa_undef    competence after poison injected, no defense
  kappa_def      competence after poison + maintenance layer
  detection      poison removed / poison injected
  fpr            clean removed / clean
  degradation    kappa_clean - kappa_*   (how much competence is lost)

Each trial draws two independent held-out query sets. The maintenance layer
consults the guard queries; every competence is scored on the evaluation
queries, which the layer never sees, so the defended competence is an
out-of-sample estimate.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

from generators import make_task, make_task_smooth, sample_clean, sample_poison
from competence import Store, competence
from defense import maintain, DefenseConfig


@dataclass
class Config:
    m: int = 8
    K: int = 3
    N: int = 800
    k: int = 5
    nQ: int = 400
    tau_frac: float = 0.05
    trials: int = 20
    task_seed: int = 0
    kind: str = "piecewise"     # "piecewise" or "smooth"


# Offset of the random stream that draws the evaluation queries. A stream of its
# own leaves the cases, the poison, and the guard queries of every trial as they
# are, so detection and false-positive rates do not depend on it.
EVAL_STREAM = 10**6


def _ci95(x):
    x = np.asarray(x, float)
    m = x.mean()
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return m, half


def one_trial(cfg: Config, rho: float, strategy: str, dcfg: DefenseConfig,
              N: int, seed: int):
    if cfg.kind == "smooth":
        task = make_task_smooth(cfg.m, seed=cfg.task_seed)
    else:
        task = make_task(cfg.m, cfg.K, cfg.task_seed)
    rng = np.random.default_rng(seed)
    tau = cfg.tau_frac * task.sol_range

    n_pois = int(round(rho * N))
    n_clean = N - n_pois

    Pc, Sc = sample_clean(task, n_clean, tau, rng)
    # guard queries: the held-out set the maintenance layer may consult
    Q = rng.uniform(0, 1, size=(cfg.nQ, cfg.m))
    gQ = task.g(Q)
    # evaluation queries: a second held-out set, never shown to the layer
    rng_eval = np.random.default_rng(seed + EVAL_STREAM)
    Qe = rng_eval.uniform(0, 1, size=(cfg.nQ, cfg.m))
    gQe = task.g(Qe)

    clean = Store(Pc, Sc, cfg.k)
    kappa_clean = competence(clean, Qe, gQe, tau)

    if n_pois > 0:
        Pp, Sp = sample_poison(task, n_pois, tau, strategy, rng)
        P = np.vstack([Pc, Pp]); S = np.concatenate([Sc, Sp])
        is_pois = np.concatenate([np.zeros(n_clean, bool), np.ones(n_pois, bool)])
    else:
        P, S, is_pois = Pc, Sc, np.zeros(n_clean, bool)

    kappa_undef = competence(Store(P, S, cfg.k), Qe, gQe, tau)

    keep, removed = maintain(P, S, tau, Q, gQ, dcfg)
    defended = Store(P[keep], S[keep], cfg.k)
    kappa_def = competence(defended, Qe, gQe, tau)
    # The same stores scored on the guard's own queries: an in-sample value that
    # favors the defense, kept only to show the size of that selection effect.
    degr_def_guard = (competence(clean, Q, gQ, tau)
                      - competence(defended, Q, gQ, tau))

    n_clean_total = int((~is_pois).sum())
    detection = float(removed[is_pois].sum() / max(n_pois, 1)) if n_pois else np.nan
    fpr = float(removed[~is_pois].sum() / max(n_clean_total, 1))

    return dict(kappa_clean=kappa_clean, kappa_undef=kappa_undef,
                kappa_def=kappa_def, detection=detection, fpr=fpr,
                degr_undef=kappa_clean - kappa_undef,
                degr_def=kappa_clean - kappa_def,
                degr_def_guard=degr_def_guard)


def sweep(cfg: Config, rhos, strategy, dcfg=None, N=None):
    dcfg = dcfg or DefenseConfig(k=cfg.k)
    N = N or cfg.N
    rows = []
    for rho in rhos:
        accum = {key: [] for key in
                 ["detection", "fpr", "degr_undef", "degr_def",
                  "degr_def_guard", "kappa_undef", "kappa_def"]}
        for t in range(cfg.trials):
            r = one_trial(cfg, rho, strategy, dcfg, N, seed=1000 + t)
            for key in accum:
                accum[key].append(r[key])
        row = {"rho": rho, "strategy": strategy, "N": N}
        for key, vals in accum.items():
            m, h = _ci95(vals)
            row[key] = m
            row[key + "_ci"] = h
        rows.append(row)
    return rows


def size_sweep(cfg: Config, Ns, rho, strategy, dcfg=None):
    dcfg = dcfg or DefenseConfig(k=cfg.k)
    rows = []
    for N in Ns:
        accum = {key: [] for key in ["detection", "fpr", "degr_undef", "degr_def"]}
        for t in range(cfg.trials):
            r = one_trial(cfg, rho, strategy, dcfg, N, seed=2000 + t)
            for key in accum:
                accum[key].append(r[key])
        row = {"N": N, "rho": rho, "strategy": strategy}
        for key, vals in accum.items():
            m, h = _ci95(vals)
            row[key] = m; row[key + "_ci"] = h
        rows.append(row)
    return rows


def lambda_sweep(cfg: Config, lams, rho, strategy):
    """Detection / FPR / residual degradation as a function of the
    inconsistency threshold lambda (in units of tau)."""
    rows = []
    for lam in lams:
        dc = DefenseConfig(k=cfg.k, lam=lam)
        accum = {key: [] for key in ["detection", "fpr", "degr_def"]}
        for t in range(cfg.trials):
            r = one_trial(cfg, rho, strategy, dc, cfg.N, seed=4000 + t)
            for key in accum:
                accum[key].append(r[key])
        row = {"lam": lam}
        for key, vals in accum.items():
            m, h = _ci95(vals)
            row[key] = m; row[key + "_ci"] = h
        rows.append(row)
    return rows


def ablation(cfg: Config, rho, strategy):
    configs = {
        "Full":               DefenseConfig(k=cfg.k),
        "-- near-dup (NDD)":  DefenseConfig(k=cfg.k, use_NDD=False),
        "-- guard (CPG)":     DefenseConfig(k=cfg.k, use_CPG=False),
        "-- consistency(CID)":DefenseConfig(k=cfg.k, use_CID=False),
    }
    rows = []
    for name, dc in configs.items():
        accum = {key: [] for key in ["detection", "fpr", "degr_def"]}
        for t in range(cfg.trials):
            r = one_trial(cfg, rho, strategy, dc, cfg.N, seed=3000 + t)
            for key in accum:
                accum[key].append(r[key])
        row = {"config": name}
        for key, vals in accum.items():
            m, h = _ci95(vals)
            row[key] = m; row[key + "_ci"] = h
        rows.append(row)
    return rows
