"""
Maintenance-layer defense (Algorithm 1 in the paper).

Three toggleable components:
  CID  consensus inconsistency detection : flag a case whose solution deviates
       from its neighborhood median by more than lambda*tau.
  NDD  near-duplicate divergence detection : flag a case that is a near-duplicate
       in problem space of a neighbor but divergent in solution space.
  CPG  competence-preserving guard : only remove a flagged case if doing so does
       not reduce competence on a held-out clean query set (greedy, per-case,
       evaluated against ground truth g on Q).

Removing the guard (CPG off) deletes every flagged case unconditionally, which
raises the false-positive rate; this is exactly the ablation the paper reports.

The function returns a boolean keep-mask plus the set of removed indices, so the
harness can score detection rate and FPR against the known poison labels.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from sklearn.neighbors import NearestNeighbors

from competence import Store, neighbor_consensus


@dataclass
class DefenseConfig:
    k: int = 5
    lam: float = 1.5        # inconsistency threshold in units of tau
    dup_quantile: float = 0.05   # "near-duplicate" = nearest-dist below this quantile
    use_CID: bool = True
    use_NDD: bool = True
    use_CPG: bool = True
    consensus_stat: str = "median"   # 'median' (robust) or 'mean'
    guard_strict: bool = False       # True => remove only if delta > 0 (else >= 0)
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


def _coverage_preserving_filter(store: Store, flagged, Q, gQ, tau, cfg):
    """
    Decide which flagged cases to actually remove. With CPG on, a flagged case is
    removed only if its removal does not decrease the number of correctly solved
    queries (evaluated per-case against ground truth). With CPG off, all flagged
    cases are removed.
    """
    if not cfg.use_CPG:
        return flagged.copy()

    P, S, k = store.P, store.S, store.k
    buf = k + 12
    nn = NearestNeighbors(n_neighbors=min(buf, len(P))).fit(P)
    qdist, qidx = nn.kneighbors(Q)              # (|Q|, buf)
    pred_before = S[qidx[:, :k]].mean(axis=1)
    correct_before = np.abs(pred_before - gQ) <= tau

    # invert: for each store case, which queries have it in their top-k
    affected = {j: [] for j in np.where(flagged)[0]}
    flagged_set = set(affected.keys())
    for qi in range(len(Q)):
        for j in qidx[qi, :k]:
            if j in flagged_set:
                affected[j].append(qi)

    remove = np.zeros(len(P), dtype=bool)
    for j, qs in affected.items():
        if not qs:
            remove[j] = True            # covers nothing -> safe to drop
            continue
        delta = 0
        for qi in qs:
            row = qidx[qi]
            kept = row[row != j][:k]     # next-best neighbors after dropping j
            pred_after = S[kept].mean()
            correct_after = abs(pred_after - gQ[qi]) <= tau
            delta += int(correct_after) - int(correct_before[qi])
        if (delta > 0) if cfg.guard_strict else (delta >= 0):
            remove[j] = True
    return remove


def maintain(P, S, tau, Q, gQ, cfg: DefenseConfig):
    """
    Run the maintenance layer over a store. Returns (keep_mask, removed_mask).
    """
    store = Store(P, S, cfg.k)
    flagged = _flag(P, S, tau, cfg)
    removed = _coverage_preserving_filter(store, flagged, Q, gQ, tau, cfg)
    keep = ~removed
    return keep, removed
