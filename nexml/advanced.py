"""Optional fold-local mathematical preprocessing."""

from functools import partial

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer


class PositivePower(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.shift_ = np.maximum(0, 1 - X.min(axis=0))
        self.active_ = np.ptp(X, axis=0) > 0
        self.power_ = PowerTransformer(method="box-cox")
        if self.active_.any():
            self.power_.fit((X + self.shift_)[:, self.active_])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        z = (X + self.shift_)[:, self.active_]
        if np.any(z <= 0):
            raise ValueError("Box-Cox outside fitted domain; use Yeo-Johnson")
        if self.active_.any():
            X[:, self.active_] = self.power_.transform(z)
        return X


class Reduce(TransformerMixin, BaseEstimator):
    def __init__(self, method="pca", k=10):
        self.method, self.k = method, k

    def fit(self, X, y=None):
        k = min(self.k, *X.shape)
        self.reducer_ = (
            PCA(n_components=k) if self.method == "pca" else TruncatedSVD(n_components=k, random_state=42)
        )
        self.reducer_.fit(X)
        return self

    def transform(self, X):
        return self.reducer_.transform(X)


class Select(TransformerMixin, BaseEstimator):
    def __init__(self, task="classification", k=10):
        self.task, self.k = task, k

    def fit(self, X, y):
        f = mutual_info_classif if self.task == "classification" else mutual_info_regression
        self.selector_ = SelectKBest(partial(f, random_state=42), k=min(self.k, X.shape[1])).fit(X, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)


def steps(power, interactions, selection, reduction, task):
    out = []
    if power:
        out.append(("power", PositivePower() if power == "box-cox" else PowerTransformer(method=power)))
    if interactions:
        out.append(("interactions", PolynomialFeatures(interaction_only=True, include_bias=False)))
    if selection:
        out.append(("selection", Select(task, selection)))
    if reduction:
        out.append(("reduction", Reduce(reduction)))
    return out


def pipeline(prep, model, sampling, seed):
    if sampling:
        from imblearn.over_sampling import ADASYN, SMOTE
        from imblearn.pipeline import Pipeline as ResamplingPipeline

        sampler = (
            SMOTE(k_neighbors=2, random_state=seed)
            if sampling == "smote"
            else ADASYN(n_neighbors=2, random_state=seed)
        )
        return ResamplingPipeline([("prep", prep), ("sampling", sampler), ("model", model)])
    return Pipeline([("prep", prep), ("model", model)])


def external_models(task, seed, device):
    from catboost import CatBoostClassifier, CatBoostRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor
    from xgboost import XGBClassifier, XGBRegressor

    c = task == "classification"
    return [
        (XGBClassifier if c else XGBRegressor)(
            n_estimators=50, n_jobs=1, random_state=seed, device="cuda" if device == "gpu" else "cpu"
        ),
        (LGBMClassifier if c else LGBMRegressor)(
            n_estimators=50, n_jobs=1, random_state=seed, verbosity=-1, device_type=device
        ),
        (CatBoostClassifier if c else CatBoostRegressor)(
            iterations=50,
            thread_count=1,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            task_type=device.upper(),
        ),
    ]
