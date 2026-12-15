import numpy as np
import pandas as pd
import pytest

from nexml import NEXMLConfig, benchmark_models
from nexml.detection.data_drift import adjust_pvalues
from nexml.validation.conformal import bootstrap_metric_ci
from nexml.validation.performance import metric_fn


def test_metric_validation():
    with pytest.raises(ValueError):
        NEXMLConfig(metric="accurcy")
    assert metric_fn("roc_auc", "classification")([0, 1], [0.1, 0.9]) == 1


def test_fdr():
    r = adjust_pvalues(pd.DataFrame({"p_value": [0.01, 0.04, 0.9]}))
    assert np.allclose(r.adjusted_p_value, [0.03, 0.06, 0.9])


def test_bootstrap_point():
    y = np.arange(20)
    p = y + 1
    assert bootstrap_metric_ci(y, p, task="regression")["point"] == 1


def test_benchmark():
    from sklearn.datasets import load_iris

    X, y = load_iris(return_X_y=True, as_frame=True)
    r = benchmark_models(X, y, a=5, cv=2)
    assert len(r["all_results"]) == 10 and len(r["top_results"]) == 5
