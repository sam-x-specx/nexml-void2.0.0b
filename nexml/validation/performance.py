"""Metric computation."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def _avg(y_true) -> str:
    """Binary 0/1 tasks score the positive class; everything else is weighted."""
    labels = set(np.unique(y_true).tolist())
    return "binary" if labels <= {0, 1} else "weighted"


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str = "classification",
    y_score: np.ndarray | None = None,
) -> dict:
    """All metrics for a task.

    ``roc_auc`` needs scores or probabilities, not hard labels, so it is only
    computed when ``y_score`` is given (otherwise NaN).
    """
    if task == "classification":
        auc = float("nan")
        if y_score is not None:
            try:
                if len(np.unique(y_true)) > 1:
                    auc = float(auc_score(y_true, y_score))
            except Exception:
                logger.warning(
                    "AUC calculation failed.",
                    exc_info=True,
                )
        kw = dict(average=_avg(y_true), zero_division=0)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, **kw)),
            "recall": float(recall_score(y_true, y_pred, **kw)),
            "f1": float(f1_score(y_true, y_pred, **kw)),
            "roc_auc": auc,
        }
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def auc_score(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, p, multi_class="ovr", average="weighted"))
    except ValueError:
        return float("nan")


def prediction_scores(model, X):
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        return p[:, 1] if p.shape[1] == 2 else p
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def metric_fn(metric: str, task: str) -> Callable[[np.ndarray, np.ndarray], float]:
    """Single-metric scorer (fast enough to call inside a bootstrap loop)."""
    allowed = {
        "classification": {"accuracy", "precision", "recall", "f1", "roc_auc"},
        "regression": {"mae", "rmse", "r2"},
    }
    if metric not in allowed.get(task, set()):
        raise ValueError(f"Unsupported metric {metric!r} for {task}")
    if metric == "roc_auc":
        return auc_score
    if task == "classification":

        def score(y, p):
            kw = dict(average=_avg(y), zero_division=0)
            if metric == "accuracy":
                return float(accuracy_score(y, p))
            if metric == "precision":
                return float(precision_score(y, p, **kw))
            if metric == "recall":
                return float(recall_score(y, p, **kw))
            return float(f1_score(y, p, **kw))

        return score

    def reg(y, p):
        if metric == "rmse":
            return float(np.sqrt(mean_squared_error(y, p)))
        if metric == "r2":
            return float(r2_score(y, p))
        return float(mean_absolute_error(y, p))

    return reg
