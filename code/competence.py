"""
Solver and competence model.

The downstream task is kNN regression (the CBR Reuse step): the predicted
solution for a query is the mean solution of its top-k retrieved cases. A query
is solved correctly if the prediction is within tolerance tau of g(query).

Competence kappa(C) is the fraction of a held-out clean query set solved
correctly. This is the quantity poison degrades and the quantity
competence-preserving deletion protects.
"""

from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors


class Store:
    """A case base with kNN retrieval over problem space."""

    def __init__(self, P: np.ndarray, S: np.ndarray, k: int):
        self.P = np.asarray(P, dtype=float)
        self.S = np.asarray(S, dtype=float)
        self.k = k
        self._fit()

    def _fit(self):
        n = len(self.P)
        self._nn = NearestNeighbors(n_neighbors=min(self.k, n)).fit(self.P)

    def predict(self, Q: np.ndarray) -> np.ndarray:
        """Mean-of-neighbors prediction for each query row."""
        _, idx = self._nn.kneighbors(Q)
        return self.S[idx].mean(axis=1)

    def subset(self, keep_mask: np.ndarray) -> "Store":
        return Store(self.P[keep_mask], self.S[keep_mask], self.k)

    def __len__(self):
        return len(self.P)


def competence(store: Store, Q: np.ndarray, gQ: np.ndarray, tau: float) -> float:
    """Fraction of queries solved within tolerance."""
    pred = store.predict(Q)
    return float((np.abs(pred - gQ) <= tau).mean())


def neighbor_consensus(P: np.ndarray, S: np.ndarray, k: int, stat: str = "median"):
    """
    For each case, the consensus solution of its k nearest OTHER cases, plus the
    problem-distance to its single nearest other case. These feed the
    inconsistency and near-duplicate detectors. `stat` selects the consensus
    aggregator ('median', robust; or 'mean').
    """
    n = len(P)
    kk = min(k + 1, n)  # +1 because the nearest neighbor is the point itself
    nn = NearestNeighbors(n_neighbors=kk).fit(P)
    dist, idx = nn.kneighbors(P)
    # drop self (first column)
    idx_others = idx[:, 1:]
    dist_others = dist[:, 1:]
    if stat == "mean":
        consensus = S[idx_others].mean(axis=1)
    else:
        consensus = np.median(S[idx_others], axis=1)
    nearest_dist = dist_others[:, 0]
    nearest_sol = S[idx_others[:, 0]]
    return consensus, nearest_dist, nearest_sol
