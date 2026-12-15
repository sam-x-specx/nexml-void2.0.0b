# NEXML Void — 2.0.0b5

**Nonlinear Evolutionary eXtensible Mathematical Learning**

Mathematical AutoML, Machine Learning Reliability, Failure Diagnosis and Adaptive Recovery.

![Version](https://img.shields.io/badge/version-2.0.0b5-blue)
![Release](https://img.shields.io/badge/release-Void-black)
![Status](https://img.shields.io/badge/status-Beta-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/language-Python-blue)

---

## Overview

NEXML Void is a mathematically driven machine learning framework designed to simplify model development, automate algorithm selection, investigate model failures and evaluate corrective interventions.

Unlike conventional AutoML frameworks focused primarily on predictive performance, NEXML combines automated machine learning with statistical diagnostics, mathematical optimization, data quality analysis and validated recovery.

NEXML supports both classification and regression through a unified Python interface.

**Learn. Optimize. Diagnose. Validate. Recover.**

## Installation

### Stable release — NEXML Aegis

```bash
pip install nexml==1.0.1
```

### Development beta — NEXML Void

```bash
pip install nexml==2.0.0b5
```

### Advanced mathematical dependencies

```bash
pip install "nexml[advanced]==2.0.0b5"
```

### Install the latest prerelease

```bash
pip install --upgrade --pre nexml
```

### Local development

```bash
pip install -e .
```

With optional advanced dependencies:

```bash
pip install -e ".[advanced]"
```

## Quick Start

Train, evaluate and automatically select a machine learning algorithm using a low-code interface.

```python
from nexml import run

result = run(
    "dataset.csv",
    target="target",
    metric="auto",
    cv=5,
    tune=True,
)

print(result.summary())
```

Access the selected model and evaluation results:

```python
print(result.best_algorithm_)
print(result.leaderboard_)
print(result.test_metrics_)
print(result.importance_)
print(result.recommendations_)
```

Generate predictions:

```python
predictions = result.predict(new_data)
```

Export the trained model:

```python
result.export("nexml_model")
```

---

## Core Capabilities

### 1. Automated Machine Learning

- Automatic algorithm evaluation and selection.
- Classification and regression.
- Cross-validation-based model ranking.
- Hyperparameter optimization.
- Automatic numerical and categorical preprocessing.
- Missing-value handling.
- Feature importance analysis.
- Model performance comparison.
- Model export.
- Engineering recommendations.

### 2. Advanced Mathematical Preprocessing

NEXML Void introduces optional mathematical transformations and feature engineering techniques.

| Technique | Purpose |
|---|---|
| Yeo–Johnson transformation | Reduce skewness, including nonpositive data |
| Box–Cox transformation | Transform strictly positive distributions |
| Feature interactions | Capture nonlinear feature relationships |
| Mutual information | Information-theoretic feature selection |
| Principal Component Analysis | Dimensionality reduction |
| Truncated SVD | Low-rank dimensionality reduction |
| Sparse categorical encoding | Improve high-cardinality data handling |
| Rare-category grouping | Control categorical feature expansion |

Advanced transformations are opt-in and must be evaluated against the requirements of the dataset.

### 3. Intelligent Classification

NEXML provides adaptive classification capabilities for imbalanced datasets.

- Automatic metric selection.
- Minority-class evaluation.
- Class-frequency-based weighting.
- Automatic decision threshold optimization.
- F-beta threshold optimization.
- Cost-sensitive threshold selection.
- Average precision and ROC-AUC evaluation.
- Balanced accuracy.
- SMOTE oversampling.
- ADASYN oversampling.

For binary classification, a training imbalance ratio of at least 10:1 activates average precision as the default automatic ranking metric.

Compatible estimators can use inverse-frequency class weighting:

**w(c) = N / (K × n(c))**

Where:

- N is the total number of training observations.
- K is the number of classes.
- n(c) is the number of observations belonging to class c.

### 4. Advanced Optimization

NEXML supports optional Bayesian hyperparameter optimization through Optuna.

Additional model backends include:

- XGBoost.
- LightGBM.
- CatBoost.

GPU execution is experimental and depends on hardware, drivers and backend compatibility.

CPU execution remains the default.

### 5. Drift Detection

NEXML identifies potential changes in incoming data using:

- Kolmogorov–Smirnov statistical tests.
- Chi-square drift detection.
- PCA and SVD multivariate drift analysis.
- FFT spectral drift analysis.
- Missing-value detection.
- Unseen-category detection.
- Label distribution analysis.
- Concept drift analysis.

### 6. Mathematical Failure Diagnosis

NEXML investigates potential contributors to model degradation using:

- Bayesian cause probabilities.
- Information-theoretic ranking.
- Graph-based PageRank analysis.
- Feature-level diagnostics.
- Segment-level analysis.
- Statistical distribution comparisons.

Diagnostic results identify potential contributors rather than establishing definitive causal relationships.

### 7. Label Quality Analysis

NEXML investigates potentially incorrect or inconsistent target labels through:

- Confidence-learning-based noise detection.
- Residual-quantile analysis for regression.
- k-Nearest Neighbors consistency analysis.
- Label consistency evaluation.
- Potential label-error reporting.

### 8. Validated Adaptive Recovery

NEXML evaluates candidate corrective actions and compares their performance using held-out validation data.

Recovery decisions use the EGFDR objective:

**J(a) = gain − λ₁ × cost − λ₂ × risk**

Where:

- J(a) represents the objective value of a corrective action.
- Gain represents estimated performance improvement.
- Cost represents the estimated intervention cost.
- Risk represents estimated recovery uncertainty.
- λ₁ and λ₂ control the relative penalties.

Recovery evaluation incorporates performance improvement, estimated cost, estimated risk, 95% bootstrap confidence intervals and task-aware metric direction.

Recovery is not guaranteed. An intervention must satisfy independent validation requirements before its improvement can be considered supported.

### 9. Progressive Diagnostic Reporting

| Level | Description |
|---|---|
| L1 | Plain-English diagnostic verdict |
| L2 | Engineering summary and recommendations |
| L3 | Detailed mathematical diagnostics |

---

## Advanced AutoML Example

The following example enables advanced mathematical preprocessing, feature engineering, dimensionality reduction, synthetic sampling and Bayesian optimization.

```python
from nexml import run

result = run(
    "creditcard.csv",
    target="Class",
    power="yeo-johnson",
    interactions=True,
    selection=10,
    reduction="pca",
    sampling="smote",
    optimizer="bayesian",
    trials=5,
    external=True,
    tune=True,
    cv=3,
    n_jobs=1,
)

print(result.summary())
```

Optional advanced dependencies must be installed before using the corresponding backends.

Synthetic sampling currently supports numeric classification datasets only.

## Imbalanced Classification Example

```python
from nexml import run

result = run(
    "creditcard.csv",
    target="Class",
    metric="auto",
    validation="time",
    time_column="Time",
    imbalance="auto",
    threshold="auto",
    beta=2,
    cv=3,
    tune=False,
    n_jobs=1,
)

print(result.summary())
print(result.threshold_)
print(result.ranking_metric_)
print(result.test_metrics_)
```

The decision threshold is selected using training-fold predictions rather than the final holdout.

For threshold-adjusted predictions, use:

```python
predictions = result.predict(new_data)
```

Do not bypass the optimized threshold by directly calling `result.best_model_.predict()`.

### Cost-Sensitive Learning

```python
result = run(
    "creditcard.csv",
    target="Class",
    imbalance="auto",
    threshold="auto",
    costs=(50, 5000),
    cv=3,
)
```

The costs parameter represents:

```python
costs = (
    false_positive_cost,
    false_negative_cost,
)
```

The values above are illustrative. Actual costs must be determined from the application.

---

## Machine Learning Reliability Engine

NEXML can analyze an existing trained machine learning model independently of its AutoML workflow.

### Classification

```python
from nexml import NEXML

engine = NEXML(
    model=trained_model,
    task="classification",
)

engine.fit(
    reference_data=X_train,
    reference_target=y_train,
)

report = engine.analyze(
    new_data=X_new,
    new_target=y_new,
)

print(report.plain_english)
print(report.summary())

report.expert_diagnostics()
```

### Regression

```python
from nexml import NEXML

engine = NEXML(
    model=regressor,
    task="regression",
)

engine.fit(
    reference_data=X_train,
    reference_target=y_train,
)

report = engine.analyze(
    new_data=X_new,
    new_target=y_new,
)

print(report.plain_english)
```

The trained model, reference data and incoming data must be supplied by the user.

### Record-Aware Validation

NEXML supports observation IDs to distinguish independent records that contain identical feature values.

```python
engine.fit(
    X_train,
    y_train,
    reference_ids=train_ids,
)

report = engine.analyze(
    X_test,
    y_test,
    overlap_policy="record",
    new_ids=test_ids,
)
```

Observation IDs must be globally stable, unique and nonmissing within each dataset.

For explicit validation data, use `validation_ids`. For recent training data, use `recent_ids`.

Record-aware validation trusts caller-provided provenance. It cannot detect duplicate observations that have been assigned misleading identifiers.

### Algorithm Benchmarking

```python
from nexml import benchmark_models

benchmark = benchmark_models(
    X,
    y,
    a=10,
)
```

Algorithm benchmarking can also be enabled through the reliability engine:

```python
report = engine.analyze(
    new_data=X_new,
    new_target=y_new,
    a=10,
)

print(report.programmer_recommendations)
print(report.algorithm_benchmark)
```

The standalone benchmark is intended for IID tabular data. Use appropriate independent validation for grouped or temporal datasets.

---

## Framework Architecture

```text
NEXML Void
│
├── Data Intelligence
│   ├── Data Quality Analysis
│   ├── Missing-Value Handling
│   └── Dataset Validation
│
├── Mathematical Preprocessing
│   ├── Power Transformations
│   ├── Feature Interactions
│   ├── Mutual Information
│   ├── PCA
│   └── SVD
│
├── Automated Machine Learning
│   ├── Classification
│   ├── Regression
│   ├── Algorithm Selection
│   ├── Imbalance Handling
│   └── Hyperparameter Optimization
│
├── Reliability Engine
│   ├── Drift Detection
│   ├── Bayesian Diagnosis
│   ├── Graph-Based Analysis
│   └── Label Quality Analysis
│
├── Recovery Engine
│   ├── Corrective Interventions
│   ├── Risk Estimation
│   └── Independent Validation
│
└── Reporting Engine
    ├── Plain-English Reports
    ├── Engineering Recommendations
    └── Mathematical Diagnostics
```

This diagram represents the framework's logical architecture rather than its literal directory structure.

---

## Mathematical Foundations

| Mathematical domain | Application |
|---|---|
| Probability theory | Uncertainty and risk estimation |
| Bayesian inference | Potential cause diagnosis |
| Linear algebra | PCA and SVD |
| Information theory | Feature selection and diagnostic ranking |
| Statistical hypothesis testing | Distribution drift detection |
| Numerical optimization | Recovery objective evaluation |
| Bayesian optimization | Hyperparameter search |
| Graph theory | Root-cause ranking |
| Fourier analysis | Spectral drift detection |
| Bootstrap statistics | Recovery confidence intervals |
| Cost-sensitive optimization | Classification threshold selection |

---

## Real-World Benchmark Results

NEXML Void 2.0.0b5 was evaluated locally on five real-world datasets using three-fold cross-validation, automatic metric selection and disabled hyperparameter tuning.

### Benchmark Summary

| Dataset | Records | Features | Selected algorithm | Test score |
|---|---:|---:|---|---:|
| Breast Cancer Wisconsin | 569 | 30 | Logistic Regression | 97.37% accuracy |
| Diabetes | 442 | 10 | Linear Regression | R² = 0.5115 |
| Iris | 150 | 4 | Linear Discriminant Analysis | 100% accuracy |
| Wine | 178 | 13 | Linear Discriminant Analysis | 100% accuracy |
| Handwritten Digits | 1,797 | 64 | Support Vector Classifier | 98.33% accuracy |

### Classification Metrics

| Dataset | Accuracy | Balanced accuracy | F1-score |
|---|---:|---:|---:|
| Breast Cancer | 97.37% | 96.71% | 97.36% |
| Iris | 100% | 100% | 100% |
| Wine | 100% | 100% | 100% |
| Digits | 98.33% | 98.29% | 98.32% |

### Regression Metrics

| Metric | Diabetes dataset |
|---|---:|
| R² | 0.511534 |
| MAE | 39.937570 |
| RMSE | 49.570518 |

### Computational Performance

| Dataset | Execution time |
|---|---:|
| Breast Cancer | 7.550 seconds |
| Diabetes | 3.812 seconds |
| Iris | 4.806 seconds |
| Wine | 5.582 seconds |
| Digits | 53.089 seconds |
| Total | 74.839 seconds |

### Overall Results

- Datasets completed: 5/5.
- Total dataset observations: 3,136.
- Mean classification accuracy: 98.93%.
- Failed dataset executions: 0.

These results represent a limited local benchmark. They do not establish superiority over other AutoML frameworks, industrial scalability or suitability for clinical applications.

Execution times depend on hardware, software configuration and enabled algorithms.

---

## Critical Testing and Reliability

Development testing has investigated the following conditions:

| Test area | Reported status |
|---|---|
| Severe class imbalance | Passed initial test |
| Missing values | Passed initial test |
| Unseen categorical values | Passed initial test |
| Duplicate feature overlap | Passed initial test |
| Single-class input rejection | Passed initial test |
| Noisy labels | Exploratory testing |
| Distribution shift | Further recovery verification required |
| Target leakage | Known limitation |

### Code Quality and Security

| Verification | Status |
|---|---|
| Ruff lint | Passed local verification |
| Ruff formatting | Passed local verification |
| Bandit security scan | Zero reported findings in latest supplied scan |
| Dependency vulnerability audit | No known vulnerabilities reported for audited dependencies |
| Statement coverage | 77% in previous coverage report |
| Advanced dependency imports | Passed local verification |
| GPU training | Pending comprehensive verification |
| Industrial-scale benchmarking | Pending |

The dependency audit excluded the locally installed beta package. Static analysis and successful tests do not guarantee complete security or correctness.

---

## Supported Capabilities

| Capability | Status |
|---|---|
| Binary classification | Supported |
| Multiclass classification | Supported |
| Regression | Supported |
| Automatic algorithm selection | Supported |
| Hyperparameter optimization | Supported |
| Mathematical transformations | Supported |
| Feature engineering | Supported |
| Dimensionality reduction | Supported |
| Imbalance handling | Supported |
| Threshold optimization | Supported |
| Temporal validation | Supported |
| Bayesian optimization | Optional |
| External boosting algorithms | Optional |
| GPU acceleration | Experimental |
| Drift detection | Supported |
| Label quality analysis | Supported |
| Failure diagnosis | Supported |
| Validated recovery | Supported |
| Production-scale monitoring | Under development |
| Advanced ensemble optimization | Under development |
| Hard execution time budgets | Under development |

Supported capabilities may have dataset-specific restrictions. Optional and experimental integrations require additional verification.

---

## Known Limitations

NEXML Void 2.0.0b5 is a development beta and is not intended for unrestricted mission-critical production deployment.

- Target leakage is not comprehensively detected. Features containing future information or copies of the target must be removed manually.
- Distribution-shift recovery requires further independent verification.
- GPU execution is experimental.
- Advanced external model integrations require additional testing.
- Synthetic sampling is restricted to numeric classification datasets.
- Box–Cox transformation requires strictly positive values.
- Large datasets may require substantial computational resources.
- SVM and KNN are skipped above 20,000 training rows by default.
- Algorithm filtering does not enforce a hard execution time budget.
- Exact-feature overlap checks cannot independently establish observation provenance.
- Recovery validation can remain inconclusive for low-cardinality datasets.
- Chronological validation requires an ordered time column and suitable class representation.
- Model selection and threshold tuning share cross-validation folds; the final holdout provides the independent performance estimate.
- Full probability calibration and advanced ensemble optimization remain under development.
- Comprehensive industrial-scale and competitor benchmarks remain pending.

Only load serialized joblib model files from trusted sources.

---

## Technology Stack

### Core

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn

### Optional Advanced Dependencies

- Optuna
- Imbalanced-learn
- XGBoost
- LightGBM
- CatBoost

### Development and Verification

- Pytest
- Coverage.py
- Ruff
- Bandit
- pip-audit

---

## Development

Run the test suite:

```bash
python -m pytest tests/ -v
```

Run lint verification:

```bash
ruff check .
ruff format --check .
```

Run security analysis:

```bash
bandit -r nexml
pip-audit
```

Generate coverage reports:

```bash
python -m pytest tests/ --cov=nexml --cov-branch --cov-report=term-missing --cov-report=html
```

---

## Release History

| Version | Release | Description |
|---|---|---|
| 1.0.0 | Aegis | Initial mathematical reliability framework |
| 1.0.1 | Aegis | Maintenance release |
| 2.0.0b2 | Development Preview | Validation and preprocessing improvements |
| 2.0.0b3 | Development Preview | Record-aware validation |
| 2.0.0b4 | Development Preview | Intelligent classification and threshold optimization |
| 2.0.0b5 | Void | Advanced mathematical AutoML beta |

See [CHANGELOG.md](CHANGELOG.md) and [RELEASE_NOTES.md](RELEASE_NOTES.md) for additional release information.

## Development Roadmap

- Comprehensive target leakage detection.
- Advanced mathematical verification.
- Intelligent preprocessing selection.
- Probability calibration.
- Weighted ensemble optimization.
- Computational profiling and optimization.
- Hardware-aware model selection.
- Verified GPU execution.
- Hard execution time budgets.
- Industrial-scale benchmarking.
- Adaptive recovery improvements.
- Production deployment interfaces.
- Extended security and reliability testing.

Roadmap items represent planned development rather than completed functionality.

---

## Project Information

| Property | Details |
|---|---|
| Project | NEXML |
| Full name | Nonlinear Evolutionary eXtensible Mathematical Learning |
| Release name | Void |
| Version | 2.0.0b5 |
| Release status | Development Beta |
| Category | Mathematical AutoML and Adaptive Learning Framework |
| Maintainer | NEXML Research |
| License | MIT |

**PyPI:** [https://pypi.org/project/nexml/](https://pypi.org/project/nexml/)

**GitHub:** [NEXML Repository](https://github.com/sam-x-specx/nexml-aegisv1.0.0)

## License

NEXML is distributed under the MIT License.

See the [LICENSE](LICENSE) file for details.

---

# NEXML Void

**Learn. Optimize. Diagnose. Validate. Recover.**

*Mathematics-driven machine learning intelligence.*
