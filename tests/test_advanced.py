import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from nexml import automl
from nexml.advanced import PositivePower


def test_box_cox():
    x = np.arange(-5, 10, dtype=float).reshape(-1, 1)
    assert np.isfinite(PositivePower().fit_transform(x)).all()


def test_advanced_pipeline(monkeypatch):
    monkeypatch.setattr(automl, "_models", lambda task, seed: [LogisticRegression(max_iter=500)])
    x, y = make_classification(n_samples=180, n_features=5, weights=[0.8, 0.2], random_state=42)
    df = pd.DataFrame(x)
    df.columns = [f"x{i}" for i in range(5)]
    df["y"] = y
    result = automl.run(
        df,
        "y",
        cv=2,
        tune=False,
        power="yeo-johnson",
        interactions=True,
        selection=5,
        reduction="pca",
        sampling="smote",
    )
    assert len(result.predict(df.drop(columns="y"))) == len(df)
    assert "sampling" in result.best_model_.named_steps
