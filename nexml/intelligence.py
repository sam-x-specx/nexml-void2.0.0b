"""Validation-only decision optimization."""

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def optimal_threshold(y, p, beta=1.0, costs=None):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (
        y.ndim != 1
        or p.shape != y.shape
        or set(y) != {0, 1}
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expected binary labels and finite probabilities in [0,1]")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    if costs is not None:
        fp, fn = costs
        if not np.isfinite([fp, fn]).all() or min(fp, fn) < 0 or fp + fn == 0:
            raise ValueError("Invalid costs")
        fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
        return float(thresholds[np.argmin(fp * fpr * sum(y == 0) + fn * (1 - tpr) * sum(y == 1))])
    precision, recall, thresholds = precision_recall_curve(y, p)
    b = beta**2
    d = b * precision[:-1] + recall[:-1]
    scores = np.divide((1 + b) * precision[:-1] * recall[:-1], d, out=np.zeros_like(d), where=d > 0)
    return float(thresholds[np.argmax(scores)])
