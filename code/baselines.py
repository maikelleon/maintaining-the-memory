"""
Off-the-shelf baseline detectors, so the competence-aware maintenance layer is
compared against something rather than nothing. Each returns a boolean
removal mask over the store, matched to flag a comparable budget so detection
and false-positive rates are read on the same footing.

  isolation_forest : standard unsupervised anomaly detector on standardized
                     (problem, solution) features; contamination set to the
                     injection rate (a generous, oracle-ish setting for the
                     baseline).
  global_residual  : flag cases whose solution deviates most from a global
                     kNN-regression prediction (a non-competence-aware version
                     of the inconsistency idea), thresholded to remove the same
                     fraction the maintenance layer removes.
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def isolation_forest_detect(P, S, contamination, seed=0):
    X = StandardScaler().fit_transform(np.column_stack([P, S]))
    contamination = float(min(max(contamination, 1e-3), 0.5))
    iso = IsolationForest(contamination=contamination, random_state=seed)
    pred = iso.fit_predict(X)           # -1 = outlier
    return pred == -1


def global_residual_detect(P, S, k, budget):
    """Flag the `budget` fraction of cases with the largest leave-one-out
    kNN-regression residual."""
    n = len(P)
    nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(P)
    _, idx = nn.kneighbors(P)
    pred = S[idx[:, 1:]].mean(axis=1)    # exclude self
    resid = np.abs(S - pred)
    n_flag = int(round(budget * n))
    if n_flag <= 0:
        return np.zeros(n, dtype=bool)
    thr = np.partition(resid, n - n_flag)[n - n_flag]
    return resid >= thr
