"""Low-code tabular supervised learning with isolated final evaluation."""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import discriminant_analysis, ensemble, linear_model, metrics, naive_bayes, neighbors, svm, tree
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler


def _models(task, seed):
    if task == "classification":
        return [
            linear_model.LogisticRegression(max_iter=1000),
            ensemble.RandomForestClassifier(n_estimators=80, random_state=seed),
            ensemble.ExtraTreesClassifier(n_estimators=80, random_state=seed),
            ensemble.GradientBoostingClassifier(random_state=seed),
            ensemble.AdaBoostClassifier(random_state=seed),
            tree.DecisionTreeClassifier(random_state=seed),
            neighbors.KNeighborsClassifier(),
            svm.SVC(probability=True, random_state=seed),
            naive_bayes.GaussianNB(),
            discriminant_analysis.LinearDiscriminantAnalysis(),
            ensemble.HistGradientBoostingClassifier(random_state=seed),
            linear_model.SGDClassifier(loss="log_loss", random_state=seed),
        ]
    return [
        linear_model.LinearRegression(),
        linear_model.Ridge(),
        linear_model.Lasso(),
        linear_model.ElasticNet(),
        ensemble.RandomForestRegressor(n_estimators=80, random_state=seed),
        ensemble.ExtraTreesRegressor(n_estimators=80, random_state=seed),
        ensemble.GradientBoostingRegressor(random_state=seed),
        ensemble.AdaBoostRegressor(random_state=seed),
        tree.DecisionTreeRegressor(random_state=seed),
        neighbors.KNeighborsRegressor(),
        svm.SVR(),
        ensemble.HistGradientBoostingRegressor(random_state=seed),
    ]


class AutoML:
    """Fit, compare, tune preprocessing, evaluate, explain and export a model."""

    def __init__(
        self,
        task="auto",
        a=10,
        cv=5,
        test_size=0.2,
        random_state=42,
        tune=True,
        metric=None,
        imbalance="auto",
        threshold="auto",
        beta=1.0,
        costs=None,
        n_jobs=1,
        max_rows_slow=20000,
        validation="group",
        time_column=None,
        power=None,
        interactions=False,
        selection=None,
        reduction=None,
        sampling=None,
        external=False,
        device="cpu",
        optimizer="grid",
        trials=10,
    ):
        if (
            task not in ("auto", "classification", "regression")
            or type(a) is not int
            or a < 1
            or type(cv) is not int
            or cv < 2
            or not 0 < test_size < 1
        ):
            raise ValueError("Invalid task, a, cv or test_size")
        self.task, self.a, self.cv, self.test_size, self.random_state, self.tune, self.metric = (
            task,
            a,
            cv,
            test_size,
            random_state,
            tune,
            metric,
        )

        if (
            imbalance not in ("auto", "none", "weighted")
            or threshold not in ("auto", "default")
            or validation not in ("group", "time")
        ):
            raise ValueError("Invalid policy")
        self.imbalance, self.threshold, self.beta, self.costs = imbalance, threshold, beta, costs
        self.n_jobs, self.max_rows_slow = n_jobs, max_rows_slow
        self.validation, self.time_column = validation, time_column
        if (
            power not in (None, "box-cox", "yeo-johnson")
            or reduction not in (None, "pca", "svd")
            or sampling not in (None, "smote", "adasyn")
            or device not in ("cpu", "gpu")
            or optimizer not in ("grid", "bayesian")
        ):
            raise ValueError("Invalid advanced policy")
        self.power, self.interactions, self.selection, self.reduction = (
            power,
            interactions,
            selection,
            reduction,
        )
        self.sampling, self.external, self.device, self.optimizer, self.trials = (
            sampling,
            external,
            device,
            optimizer,
            trials,
        )

    def fit(self, data, target):
        df = pd.read_csv(data) if isinstance(data, (str, Path)) else pd.DataFrame(data).copy()
        if target not in df or not df.columns.is_unique:
            raise ValueError("Target must exist and column names must be unique")
        missing_target = int(df[target].isna().sum())
        duplicates = int(df.duplicated().sum())
        df = df.dropna(subset=[target]).drop_duplicates()
        if self.validation == "time":
            if self.time_column not in df or self.time_column == target or df[self.time_column].isna().any():
                raise ValueError("Expected nonmissing time_column")
            df = df.sort_values(self.time_column, kind="stable")
        X, y = df.drop(columns=target), df[target]
        from sklearn.utils.multiclass import type_of_target

        task = (
            self.task
            if self.task != "auto"
            else ("regression" if type_of_target(y) == "continuous" else "classification")
        )
        if X.empty or X.shape[1] == 0:
            raise ValueError("Dataset must contain labeled rows and at least one feature")
        if task == "classification" and y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes")
        self.task_ = task
        self.id_like_ = [
            c
            for c in X
            if X[c].nunique(dropna=True) >= 0.95 * len(X)
            and (str(c).lower() in ("id", "uuid", "index") or str(c).lower().endswith("_id"))
        ]
        if self.id_like_:
            warnings.warn(
                f"Potential identifier leakage: review columns {self.id_like_}", UserWarning, stacklevel=2
            )
        self.columns_ = list(X.columns)
        self.numeric_ = list(X.select_dtypes(include="number").columns)
        self.categorical_ = [c for c in X if c not in self.numeric_]
        X = self._prepare(X)
        self.profile_ = {
            "rows": len(X),
            "features": len(X.columns),
            "missing_target_removed": missing_target,
            "duplicate_rows_removed": duplicates,
            "missing": X.isna().sum().to_dict(),
            "numeric_summary": X[self.numeric_].describe().to_dict() if self.numeric_ else {},
            "class_counts": y.value_counts().to_dict() if task == "classification" else {},
        }
        # Group identical feature rows so contradictory labels cannot leak across splits.
        from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

        groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
        if len(set(groups)) < 2:
            raise ValueError(
                "Too few distinct feature rows for an independent split; collect more varied data"
            )
        splits = GroupShuffleSplit(
            n_splits=32, test_size=self.test_size, random_state=self.random_state
        ).split(X, y, groups)
        for tr, te in splits if self.validation == "group" else [(np.arange(len(X)), np.arange(len(X)))]:
            if task != "classification" or (set(y.iloc[tr]) == set(y) == set(y.iloc[te])):
                break
        else:
            raise ValueError(
                "Cannot split all classes into independent groups. Check rare classes, duplicate feature rows, test_size, or specify task='regression' for integer-valued regression targets."
            )
        if self.validation == "time":
            times = df[self.time_column].to_numpy()
            cut = int(len(X) * (1 - self.test_size))
            while cut > 0 and times[cut - 1] == times[cut]:
                cut -= 1
            if not cut:
                raise ValueError("No chronological holdout")
            tr, te = np.arange(cut), np.arange(cut, len(X))
        self.train_indices_, self.test_indices_ = df.index[tr].tolist(), df.index[te].tolist()
        Xt, Xv, yt, yv = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        if task == "classification" and (set(yt) != set(y) or set(yv) != set(y)):
            raise ValueError("Split lacks a class; provide more samples or change random_state/test_size")
        folds = min(
            self.cv,
            len(set(groups[tr])),
            int(yt.value_counts().min()) if task == "classification" else len(yt) // 2,
        )
        if folds < 2:
            raise ValueError("Insufficient training samples for CV")
        split = (
            StratifiedGroupKFold(folds, shuffle=True, random_state=self.random_state)
            if task == "classification"
            else GroupKFold(folds)
        )
        if self.validation == "time":
            from sklearn.model_selection import TimeSeriesSplit

            split = TimeSeriesSplit(folds)
        cv_splits = list(
            split.split(Xt, yt) if self.validation == "time" else split.split(Xt, yt, groups[tr])
        )
        if self.validation == "time":
            t = df[self.time_column].to_numpy()[tr]
            cv_splits = [(a[t[a] < t[b[0]]], b) for a, b in cv_splits]
        if any(
            not len(a)
            or (task == "classification" and (set(yt.iloc[a]) != set(yt) or set(yt.iloc[b]) != set(yt)))
            for a, b in cv_splits
        ):
            raise ValueError("CV fold lacks observations or a class; reduce cv or collect data")
        scoring = (
            {
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
                "f1": "f1_weighted",
                "precision": "precision_weighted",
                "recall": "recall_weighted",
            }
            if task == "classification"
            else {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
        )
        binary = task == "classification" and yt.nunique() == 2
        self.positive_class_ = yt.value_counts().idxmin() if binary else None
        severe = binary and yt.value_counts().max() / yt.value_counts().min() >= 10
        if binary:
            from sklearn.metrics import make_scorer

            for key, func in [
                ("minority_f1", metrics.f1_score),
                ("minority_recall", metrics.recall_score),
                ("minority_precision", metrics.precision_score),
            ]:
                scoring[key] = make_scorer(func, pos_label=self.positive_class_, zero_division=0)
            scoring["average_precision"] = make_scorer(
                metrics.average_precision_score,
                response_method="predict_proba",
                pos_label=self.positive_class_,
            )
        rank = (
            (None if self.metric == "auto" else self.metric)
            or ("average_precision" if severe else None)
            or (
                "balanced_accuracy"
                if task == "classification" and yt.value_counts().max() / yt.value_counts().min() > 2
                else "accuracy"
                if task == "classification"
                else "rmse"
            )
        )
        if rank not in scoring:
            raise ValueError(f"Unsupported metric: {rank}")
        self.ranking_metric_ = rank
        prep = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    self.numeric_,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                            (
                                "encode",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=True,
                                    min_frequency=2,
                                    max_categories=128,
                                ),
                            ),
                        ]
                    ),
                    self.categorical_,
                ),
            ],
            sparse_threshold=1.0,
        )
        from nexml.advanced import external_models, pipeline, steps

        if self.interactions and len(self.numeric_) > 100:
            raise ValueError("Too many numeric features for interactions")
        if self.sampling and (task != "classification" or self.categorical_):
            raise ValueError("Synthetic sampling requires numeric classification data")
        prep.transformers[0][1].steps[1:1] = steps(
            self.power, self.interactions, self.selection, self.reduction, task
        )
        candidates = _models(task, self.random_state)
        if self.external:
            candidates += external_models(task, self.random_state, self.device)
        rows = []
        fitted = {}
        for model in candidates:
            name = type(model).__name__
            row = {"algorithm": name}
            try:
                if (
                    self.max_rows_slow is not None
                    and len(Xt) > self.max_rows_slow
                    and isinstance(
                        model,
                        (svm.SVC, svm.SVR, neighbors.KNeighborsClassifier, neighbors.KNeighborsRegressor),
                    )
                ):
                    rows.append(dict(algorithm=name, status="skipped", error="Large dataset policy"))
                    continue
                if (
                    task == "classification"
                    and "class_weight" in model.get_params()
                    and (self.imbalance == "weighted" or (self.imbalance == "auto" and severe))
                ):
                    model.set_params(class_weight="balanced")
                grid = {}
                if self.tune and self.numeric_:
                    grid["prep__num__scale"] = [StandardScaler(), RobustScaler()]
                if self.tune and "max_depth" in model.get_params():
                    grid["model__max_depth"] = (
                        [None, 5]
                        if not isinstance(
                            model,
                            (ensemble.HistGradientBoostingClassifier, ensemble.HistGradientBoostingRegressor),
                        )
                        else [None, 5]
                    )
                from sklearn.base import clone

                model_prep = clone(prep)
                if isinstance(
                    model,
                    (
                        naive_bayes.GaussianNB,
                        discriminant_analysis.LinearDiscriminantAnalysis,
                        ensemble.HistGradientBoostingClassifier,
                        ensemble.HistGradientBoostingRegressor,
                    ),
                ):
                    model_prep.set_params(sparse_threshold=0.0)
                search = GridSearchCV(
                    pipeline(model_prep, model, self.sampling, self.random_state),
                    grid,
                    scoring=scoring,
                    refit=rank,
                    cv=cv_splits,
                    error_score="raise",
                    n_jobs=self.n_jobs,
                )
                if self.optimizer == "bayesian" and self.tune and grid:
                    import optuna
                    from sklearn.model_selection import cross_val_score

                    def objective(trial, grid=grid, search=search):
                        params = {k: v[trial.suggest_int(k, 0, len(v) - 1)] for k, v in grid.items()}
                        return float(
                            cross_val_score(
                                clone(search.estimator).set_params(**params),
                                Xt,
                                yt,
                                cv=cv_splits,
                                scoring=scoring[rank],
                                error_score="raise",
                            ).mean()
                        )

                    study = optuna.create_study(
                        direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.random_state)
                    )
                    study.optimize(objective, n_trials=self.trials)
                    search.param_grid = {k: [v[study.best_params[k]]] for k, v in grid.items()}
                search.fit(Xt, yt, groups=groups[tr])
                i = search.best_index_
                for k in scoring:
                    row[k] = float(search.cv_results_["mean_test_" + k][i]) * (
                        -1 if k in ("mae", "rmse") else 1
                    )
                    row[k + "_std"] = float(search.cv_results_["std_test_" + k][i])
                if not np.isfinite(row[rank]):
                    raise ValueError("Nonfinite CV score")
                row.update(status="ok", parameters={k: str(v) for k, v in search.best_params_.items()})
                fitted[name] = search.best_estimator_
            except Exception as exc:
                row.update(status="failed", error=str(exc))
            rows.append(row)
        good = sorted(
            [r for r in rows if r["status"] == "ok"],
            key=lambda r: r[rank],
            reverse=rank not in ("mae", "rmse"),
        )
        self.leaderboard_ = pd.DataFrame(good + [r for r in rows if r["status"] != "ok"])
        if not good:
            raise RuntimeError("All algorithms failed; inspect leaderboard_")
        self.best_model_ = fitted[good[0]["algorithm"]]
        self.best_algorithm_ = good[0]["algorithm"]
        self.top_results_ = pd.DataFrame(good[: self.a])
        self.threshold_ = None
        if binary and self.threshold == "auto" and (severe or self.costs is not None):
            from sklearn.base import clone

            from nexml.intelligence import optimal_threshold

            probabilities, labels = [], []
            for a, b in cv_splits:
                estimator = clone(self.best_model_).fit(Xt.iloc[a], yt.iloc[a])
                idx = list(estimator.classes_).index(self.positive_class_)
                probabilities.extend(estimator.predict_proba(Xt.iloc[b])[:, idx])
                labels.extend((yt.iloc[b] == self.positive_class_).astype(int))
            self.threshold_ = optimal_threshold(labels, probabilities, self.beta, self.costs)
        pred = self.predict(Xv)
        if task == "classification":
            self.test_metrics_ = {
                "accuracy": metrics.accuracy_score(yv, pred),
                "balanced_accuracy": metrics.balanced_accuracy_score(yv, pred),
                "f1": metrics.f1_score(yv, pred, average="weighted"),
                "confusion_matrix": metrics.confusion_matrix(
                    yv, pred, labels=self.best_model_.classes_
                ).tolist(),
            }
            if binary:
                idx = list(self.best_model_.classes_).index(self.positive_class_)
                p = self.best_model_.predict_proba(Xv)[:, idx]
                truth = (yv == self.positive_class_).astype(int)
                self.test_metrics_.update(
                    average_precision=metrics.average_precision_score(truth, p),
                    roc_auc=metrics.roc_auc_score(truth, p),
                    minority_f1=metrics.f1_score(yv, pred, pos_label=self.positive_class_, zero_division=0),
                    minority_recall=metrics.recall_score(
                        yv, pred, pos_label=self.positive_class_, zero_division=0
                    ),
                )
        else:
            self.test_metrics_ = {
                "mae": metrics.mean_absolute_error(yv, pred),
                "rmse": float(np.sqrt(metrics.mean_squared_error(yv, pred))),
                "r2": metrics.r2_score(yv, pred),
            }
        imp = permutation_importance(
            self.best_model_, Xv, yv, scoring=scoring[rank], n_repeats=3, random_state=self.random_state
        )
        self.importance_ = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
        self.recommendations_ = [
            {
                "where": f"preprocessing/{c}",
                "change": "Review missing values; pipeline imputes within training folds",
            }
            for c, n in self.profile_["missing"].items()
            if n
        ]
        self.recommendations_.extend(
            {
                "where": f"features/{c}",
                "change": "Review identifier leakage; remove if not meaningful for future predictions",
            }
            for c in self.id_like_
        )
        self.recommendations_.append(
            {
                "where": "model selection",
                "change": f"Best CV model: {self.best_algorithm_}; verify on future independent data before deployment",
            }
        )
        return self

    def _prepare(self, X):
        X = pd.DataFrame(X).copy()
        if set(X.columns) != set(self.columns_):
            raise ValueError(f"Expected columns {self.columns_}")
        X = X[self.columns_].replace([np.inf, -np.inf], np.nan)
        for c in self.categorical_:
            X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
        return X

    def predict(self, data):
        X = self._prepare(data)
        if getattr(self, "threshold_", None) is None:
            return self.best_model_.predict(X)
        classes = list(self.best_model_.classes_)
        idx = classes.index(self.positive_class_)
        return np.where(
            self.best_model_.predict_proba(X)[:, idx] >= self.threshold_, classes[idx], classes[1 - idx]
        )

    def summary(self):
        return f"Best: {self.best_algorithm_}\nCV ranking: {self.ranking_metric_}\n{self.top_results_.to_string(index=False)}\nIndependent test: {self.test_metrics_}\nRecommendations: {self.recommendations_}"

    def save(self, path):
        joblib.dump(self, path)
        return path

    def export(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.leaderboard_.to_csv(path / "leaderboard.csv", index=False)
        self.importance_.to_csv(path / "importance.csv")
        (path / "report.json").write_text(
            json.dumps(
                {
                    "profile": self.profile_,
                    "test_metrics": self.test_metrics_,
                    "recommendations": self.recommendations_,
                },
                default=str,
                indent=2,
            )
        )
        self.save(path / "model.joblib")
        return path


def run(data, target, **kwargs):
    return AutoML(**kwargs).fit(data, target)
