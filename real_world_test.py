
import json
import time
from pathlib import Path

import nexml
from nexml import run
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
    load_digits,
)

datasets = {
    "Breast Cancer": (load_breast_cancer, "classification"),
    "Diabetes": (load_diabetes, "regression"),
    "Iris": (load_iris, "classification"),
    "Wine": (load_wine, "classification"),
    "Handwritten Digits": (load_digits, "classification"),
}

results = []

print("=" * 60)
print("NEXML VOID 2.0.0b5")
print("REAL-WORLD DATASET BENCHMARK")
print("=" * 60)

for name, (loader, task) in datasets.items():

    dataset = loader(as_frame=True)
    df = dataset.frame.copy()

    print(f"\nDataset: {name}")
    print(f"Records: {len(df)}")
    print(f"Features: {df.shape[1] - 1}")
    print(f"Task: {task}")

    start = time.perf_counter()

    try:
        result = run(
            df,
            target="target",
            task=task,
            cv=3,
            tune=False,
            metric="auto",
            n_jobs=1,
        )

        elapsed = time.perf_counter() - start

        result.summary()

        report = {
            "dataset": name,
            "records": len(df),
            "features": df.shape[1] - 1,
            "task": task,
            "algorithm": str(result.best_algorithm_),
            "metrics": result.test_metrics_,
            "execution_seconds": round(elapsed, 3),
            "status": "PASSED",
        }

        print(result.leaderboard_)
        print(f"Execution time: {elapsed:.3f} seconds")

    except Exception as exc:
        report = {
            "dataset": name,
            "status": "FAILED",
            "error": str(exc),
        }

        print(f"FAILED: {exc}")

    results.append(report)

    Path("reports").mkdir(exist_ok=True)

    with open(
        "reports/real_world_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "project": "NEXML Void",
                "version": nexml.__version__,
                "results": results,
            },
            file,
            indent=4,
            default=str,
        )

print("\nBenchmark completed.")
print("Report: reports/real_world_results.json")
