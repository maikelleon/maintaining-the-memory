"""
Maintenance-layer defense (Algorithm 1 in the paper).

Three toggleable components:
  CID  consensus-inconsistency detection : flag a case whose solution deviates
       from its neighborhood median by more than lambda*tau.
  NDD  near-duplicate detection : flag a case that is a near-duplicate in
       problem space of a neighbor but divergent in solution space.
  CPG  competence-preserving guard : flagged cases are removed, except those the
       guard reinstates on the evidence of held-out clean guard queries. By
       default a flagged case is reinstated when its own solution answers more
       of the guard queries that retrieve it than it fails (its coverage exceeds
       its liability), with retrieval taken from the store without the flagged
       cases. GUARD_RULES lists the alternative rules that the paper compares.

Without the guard (use_CPG=False) every flagged case is removed.

The function returns a boolean keep-mask plus the removed mask, so the harness
can score detection rate and FPR against the known poison labels.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from sklearn.neighbors import NearestNeighbors

from competence import neighbor_consensus


# Rules of the competence-preserving guard (CPG). Each one judges a flagged
# case alone, from three counts taken on the guard queries:
#   r      guard queries that retrieve the case
#   h      of those, the ones the case's own solution answers within tau
#   delta  change in the number of solved guard queries that the case brings
# The removal tests take the counts in the unmodified store (delta is the
# effect of deleting the case). The reinstatement tests take them in the store
# without the flagged cases (delta is the effect of returning the case).
REMOVAL_RULES = {
    "removal":        lambda r, h, d: (r == 0) | (d >= 0),   # remove unless the count drops
    "removal_strict": lambda r, h, d: (r == 0) | (d > 0),    # remove only if the count rises
}
REINSTATEMENT_RULES = {
    "gain":           lambda r, h, d: d >= 1,                # keep if the count rises
    "gain2":          lambda r, h, d: d >= 2,
    "no_loss":        lambda r, h, d: (r >= 1) & (d >= 0),   # keep unless the count drops
    "covers":         lambda r, h, d: h >= 1,                # keep if it answers a query
    "covers2":        lambda r, h, d: h >= 2,
    "net_coverage":   lambda r, h, d: h > r - h,             # answers more than it fails (default)
    "covers_gain":    lambda r, h, d: (h >= 1) & (d >= 1),
    "covers_no_loss": lambda r, h, d: (h >= 1) & (d >= 0),   # answers a query, costs none
}
GUARD_RULES = tuple(REMOVAL_RULES) + tuple(REINSTATEMENT_RULES)


@dataclass
class DefenseConfig:
    k: int = 5
    lam: float = 1.5        # multiplier of tau in the flag threshold lam*tau
    dup_quantile: float = 0.05   # "near-duplicate" = nearest-dist below this quantile
    use_CID: bool = True
    use_NDD: bool = True
    use_CPG: bool = True
    consensus_stat: str = "median"   # 'median' (robust) or 'mean'
    guard: str = "net_coverage"      # rule of the guard (GUARD_RULES)
    consensus_k: int = 0             # 0 => use k; else separate neighborhood size


def _flag(P, S, tau, cfg: DefenseConfig):
    """Return a boolean array of flagged (suspected-poison) cases."""
    ck = cfg.consensus_k or cfg.k
    consensus, nearest_dist, nearest_sol = neighbor_consensus(
        P, S, ck, stat=cfg.consensus_stat)
    flagged = np.zeros(len(P), dtype=bool)
    if cfg.use_CID:
        flagged |= np.abs(S - consensus) > cfg.lam * tau
    if cfg.use_NDD:
        dup_thresh = np.quantile(nearest_dist, cfg.dup_quantile)
        near_dup = nearest_dist <= dup_thresh
        divergent = np.abs(S - nearest_sol) > cfg.lam * tau
        flagged |= (near_dup & divergent)
    return flagged


def _removal_counts(P, S, k, flagged, Q, gQ, tau):
    """(r, h, delta) of every flagged case in the unmodified store."""
    F = np.where(flagged)[0]
    buf = min(k + 1, len(P))
    _, idx = NearestNeighbors(n_neighbors=buf).fit(P).kneighbors(Q)
    top = idx[:, :k]
    correct = np.abs(S[top].mean(axis=1) - gQ) <= tau
    r = np.zeros(len(F), dtype=int)
    h = np.zeros(len(F), dtype=int)
    delta = np.zeros(len(F), dtype=int)
    for a, j in enumerate(F):
        qs = np.where((top == j).any(axis=1))[0]
        if len(qs) == 0:
            continue
        rows = idx[qs]
        kept = rows[rows != j].reshape(len(qs), -1)[:, :k]   # next-best neighbors
        after = np.abs(S[kept].mean(axis=1) - gQ[qs]) <= tau
        r[a] = len(qs)
        h[a] = int((np.abs(S[j] - gQ[qs]) <= tau).sum())
        delta[a] = int((after.astype(int) - correct[qs].astype(int)).sum())
    return F, r, h, delta


def _reinstatement_counts(P, S, k, flagged, Q, gQ, tau):
    """(r, h, delta) of every flagged case in the store without the flagged
    cases, to which the case is returned alone."""
    F = np.where(flagged)[0]
    base = ~flagged
    dist, idx = NearestNeighbors(n_neighbors=k).fit(P[base]).kneighbors(Q)
    sols = S[base][idx]
    correct = np.abs(sols.mean(axis=1) - gQ) <= tau
    partial = sols[:, :k - 1].sum(axis=1)        # the k-1 nearest stay
    D = np.sqrt(((Q[:, None, :] - P[F][None, :, :]) ** 2).sum(axis=2))
    enters = D < dist[:, [k - 1]]                # the case displaces the k-th
    with_case = np.abs((partial[:, None] + S[F][None, :]) / k - gQ[:, None]) <= tau
    own = np.abs(S[F][None, :] - gQ[:, None]) <= tau
    r = enters.sum(axis=0)
    h = (enters & own).sum(axis=0)
    delta = (enters * (with_case.astype(int)
                       - correct[:, None].astype(int))).sum(axis=0)
    return F, r, h, delta


def _guard(P, S, k, flagged, Q, gQ, tau, cfg: DefenseConfig):
    """Decide which flagged cases are removed. Without the guard, all are."""
    removed = flagged.copy()
    if not cfg.use_CPG or not flagged.any():
        return removed
    if cfg.guard in REMOVAL_RULES:
        F, r, h, delta = _removal_counts(P, S, k, flagged, Q, gQ, tau)
        removed[F] = REMOVAL_RULES[cfg.guard](r, h, delta)
    elif cfg.guard in REINSTATEMENT_RULES:
        if (~flagged).sum() < k:
            return removed
        F, r, h, delta = _reinstatement_counts(P, S, k, flagged, Q, gQ, tau)
        removed[F] = ~REINSTATEMENT_RULES[cfg.guard](r, h, delta)
    else:
        raise ValueError(f"unknown guard rule {cfg.guard!r}")
    return removed


def maintain(P, S, tau, Q, gQ, cfg: DefenseConfig):
    """
    Run the maintenance layer over a store. Returns (keep_mask, removed_mask).
    """
    P = np.asarray(P, dtype=float)
    S = np.asarray(S, dtype=float)
    flagged = _flag(P, S, tau, cfg)
    removed = _guard(P, S, cfg.k, flagged, Q, gQ, tau, cfg)
    return ~removed, removed
