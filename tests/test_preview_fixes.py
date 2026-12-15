import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from nexml import NEXML, run


def test_single_class():
    with pytest.raises(ValueError, match="two target classes"):
        run(pd.DataFrame({"x": range(20), "y": 1}), "y")


def test_bad_analysis_inputs():
    X = pd.DataFrame({"x": range(20)})
    y = np.arange(20) % 2
    engine = NEXML(DecisionTreeClassifier().fit(X, y)).fit(X, y)
    with pytest.raises(ValueError, match="at least one row"):
        engine.analyze(X.iloc[:0])
    with pytest.raises(ValueError, match="match new_data length"):
        engine.analyze(X, y[:-1])


def test_impossible_group_split():
    with pytest.raises(ValueError, match="independent groups"):
        run(pd.DataFrame({"x": [0] * 10 + [1] * 10, "y": [0] * 10 + [1] * 10}), "y")


def test_high_cardinality_and_id():
    data = pd.DataFrame({"id": range(80), "category": [f"v{i}" for i in range(80)], "y": np.arange(80) % 2})
    with pytest.warns(UserWarning, match="identifier leakage"):
        result = run(data, "y", cv=2, tune=False)
    assert result.id_like_ == ["id"]
    assert any("identifier leakage" in r["change"] for r in result.recommendations_)
    assert len(result.predict(data.drop(columns="y").head())) == 5
