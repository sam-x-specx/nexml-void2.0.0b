import numpy as np
import pandas as pd
from sklearn import discriminant_analysis, naive_bayes, svm
from sklearn import ensemble as e
from sklearn import linear_model as l
from sklearn import neighbors as n
from sklearn import tree as t
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def benchmark_models(X, y, task="classification", a=10, cv=5):
    if type(a) is not int or a < 1:
        raise ValueError("a must be positive integer")
    X = pd.DataFrame(X).replace([np.inf, -np.inf], np.nan)
    y = np.asarray(y)
    if task == "classification":
        models = [
            l.LogisticRegression(max_iter=1000),
            e.RandomForestClassifier(random_state=42),
            e.ExtraTreesClassifier(random_state=42),
            e.GradientBoostingClassifier(random_state=42),
            e.AdaBoostClassifier(random_state=42),
            t.DecisionTreeClassifier(random_state=42),
            n.KNeighborsClassifier(),
            svm.SVC(),
            naive_bayes.GaussianNB(),
            discriminant_analysis.LinearDiscriminantAnalysis(),
        ]
        cv = min(cv, int(pd.Series(y).value_counts().min()))
        split = StratifiedKFold(cv, shuffle=True, random_state=42) if cv >= 2 else None
        scoring = {
            "accuracy": "accuracy",
            "f1": "f1_weighted",
            "precision": "precision_weighted",
            "recall": "recall_weighted",
        }
        rank = "accuracy"
    elif task == "regression":
        models = [
            l.LinearRegression(),
            l.Ridge(),
            l.Lasso(),
            l.ElasticNet(),
            e.RandomForestRegressor(random_state=42),
            e.ExtraTreesRegressor(random_state=42),
            e.GradientBoostingRegressor(random_state=42),
            e.AdaBoostRegressor(random_state=42),
            t.DecisionTreeRegressor(random_state=42),
            n.KNeighborsRegressor(),
            svm.SVR(),
        ]
        cv = min(cv, len(y) // 2)
        split = KFold(cv, shuffle=True, random_state=42) if cv >= 2 else None
        scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
        rank = "rmse"
    else:
        raise ValueError("Unknown task")
    if split is None:
        return {"all_results": [], "top_results": [], "error": "Insufficient samples"}
    num = list(X.select_dtypes(include="number").columns)
    cat = [c for c in X if c not in num]
    for c in cat:
        X[c] = X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    try:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
    prep = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="__MISSING__"), enc), cat),
        ]
    )
    rows = []
    for model in models:
        row = {"algorithm": type(model).__name__}
        try:
            r = cross_validate(
                make_pipeline(prep, model), X, y, cv=split, scoring=scoring, error_score="raise", n_jobs=1
            )
            for k in scoring:
                v = r["test_" + k] * (-1 if k in ("mae", "rmse") else 1)
                row[k] = float(v.mean())
                row[k + "_std"] = float(v.std())
            if not np.isfinite(row[rank]):
                raise ValueError("Nonfinite score")
            row["status"] = "ok"
        except Exception as exc:
            row.update(status="failed", error=str(exc))
        rows.append(row)
    good = sorted(
        [r for r in rows if r["status"] == "ok"], key=lambda r: r[rank], reverse=task == "classification"
    )
    return {
        "all_results": good + [r for r in rows if r["status"] != "ok"],
        "top_results": good[:a],
        "ranking_metric": rank,
        "cv_folds": cv,
        "requested_top": a,
        "note": "Model selection CV estimates, not final test scores.",
    }
