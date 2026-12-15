import numpy as np
import pandas as pd
import pytest

from nexml import run
from nexml.intelligence import optimal_threshold


def test_threshold():
    assert optimal_threshold([0, 0, 1, 1], [0.01, 0.1, 0.2, 0.3]) == 0.2
    assert optimal_threshold([0, 0, 1, 1], [0.01, 0.1, 0.2, 0.3], costs=(1, 10)) == 0.2
    with pytest.raises(ValueError):
        optimal_threshold([0, 1], [0.1, np.nan])


def test_imbalanced_temporal(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    import nexml.automl as module

    monkeypatch.setattr(module, "_models", lambda *args: [LogisticRegression()])
    rng = np.random.default_rng(4)
    y = np.tile([1] + [0] * 19, 30)
    df = pd.DataFrame({"time": np.arange(len(y)), "signal": y + rng.normal(0, 0.2, len(y)), "label": y})
    result = run(df, "label", cv=3, tune=False, validation="time", time_column="time")
    assert result.ranking_metric_ == "average_precision"
    assert max(result.train_indices_) < min(result.test_indices_)
    assert result.threshold_ is not None
    assert result.test_metrics_["average_precision"] > 0.8
    assert result.best_model_.named_steps["model"].class_weight == "balanced"
