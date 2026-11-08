"""Detection-rate and false-positive-rate metrics, scored against the exact
poison labels the attack planted. Identical definitions to the synthetic study:

  detection = poison removed / poison injected
  fpr       = clean removed  / clean total
"""
from __future__ import annotations
import numpy as np


def detection_fpr(removed_mask: np.ndarray, poison_mask: np.ndarray):
    poison = poison_mask
    clean = ~poison_mask
    det = removed_mask[poison].sum() / max(poison.sum(), 1)
    fpr = removed_mask[clean].sum() / max(clean.sum(), 1)
    return float(det), float(fpr)
