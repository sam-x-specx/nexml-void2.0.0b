# NEXML 2.0.0b1 — development preview

Install locally: `python -m pip install -e .` (PyPI publication not verified).

```python
from nexml import run

result = run("dataset.csv", target="target", task="classification", a=10)
print(result.summary())
result.export("output")
```

Use task='regression' for numeric regression (integer targets may otherwise be inferred as classification). `cv`, `test_size`, `random_state`, `tune`, `metric` are optional. Classification metrics: accuracy, balanced_accuracy, f1, precision, recall. Regression: mae, rmse, r2. Ranking uses training CV, with a separate final test for the winner. Identical feature rows are grouped; this does not establish entity or temporal independence. Tuning compares scalers and selected tree depths only. Exported joblib files must only be loaded from trusted sources. Permutation importance is descriptive, not causal. Dense encoding can use substantial memory.

## Roadmap coverage
1. Collection: CSV/DataFrame only.
2. EDA: missing counts, numeric summary, class counts.
3. Cleaning: exact duplicate removal, missing target removal, fold-fitted imputation.
4. Transformation: not automated beyond scaling.
5. Scaling: standard/robust comparison.
6. Encoding: one-hot with unseen categories.
7–9. Selection, extraction, construction: not automated.
10. Imbalance: balanced accuracy ranking; no resampling.
11. Splitting: group identical feature rows; no temporal/entity API.
12–13. Selection/training: 12 estimators per supervised task.
14. Tuning: limited grid.
15. Evaluation: CV metrics and independent winner test.
16. Optimization: limited preprocessing and depth search.
17. Interpretation: permutation importance.
18. Saving: joblib, CSV, JSON.
19. Deployment: prediction API in Python only.
20. Monitoring: existing separate NEXML engine.

## Improvement report coverage
Overlap filtering, small-sample paired bootstrap risk, recent-data recalibration, explicit schema check, failed candidate exclusion, stage error summary, cloned label detector, segment prediction dtype, corrected stability fixture, non-TTY progress, CI and package metadata changes. Remaining: full engine refactor, pandas 4 compatibility, lint cleanup (ruff unavailable), comprehensive regression tests, dependency/security audits, external benchmarks and release verification. No claim of 10/10 or production certification.

## 2.0.0b2 follow-up
49 tests passed with DeprecationWarning treated as errors on pandas 2.2.3 / scikit-learn 1.8.0. 28 other warnings remain. Ruff unavailable; no lint pass claimed. Pandas 4 and CI matrix not executed. Low-cardinality overlap remains conservative and documented. No performance benchmark or full engine refactor performed. Rare-category grouping changes preprocessing intentionally.

## 2.0.0b3
See TEST_REPORT.md and TEST_LOG.txt for verified results and remaining blockers.
