# NEXML b5 test report
Two focused tests passed: shifted Box-Cox finite output; end-to-end Yeo-Johnson, interactions, mutual information, PCA and SMOTE with logistic regression. Full regression log confirms 54 passed, 32 warnings in 38.84 seconds, with DeprecationWarning treated as errors. Ruff/Bandit installation failed (no matching distribution available). ADASYN, SVD, Optuna, external estimators and GPU paths added but not individually verified. Calibration, ensemble optimization, hard time budgets, deployment and security audit remain pending. Optional advanced methods are not automatic. Numeric-only synthetic sampling; fixed two neighbors; Box-Cox rejects out-of-domain values. SVD operates on numeric branch, not full sparse categorical matrix. Optuna searches existing discrete grid only. GPU fallback not implemented.
..                                                                       [100%]

Full suite output:
```
......................................................                   [100%]
=============================== warnings summary ===============================
tests/test_leakage_and_metrics.py: 2 warnings
tests/test_nexml.py: 1 warning
tests/test_record_overlap.py: 2 warnings
tests/test_regression.py: 3 warnings
tests/test_v105.py: 3 warnings
tests/test_v110.py: 3 warnings
  /mnt/data/b5/nexml-project/nexml/core/engine.py:242: FutureWarning: The behavior of DataFrame concatenation with empty or all-NA entries is deprecated. In a future version, this will no longer exclude empty or all-NA columns when determining the result dtypes. To retain the old behavior, exclude the relevant entries before the concat operation.
    drift_table = pd.concat([num_drift, cat_drift], ignore_index=True)

tests/test_nexml.py::test_end_to_end_classification
tests/test_regression.py::test_end_to_end_regression
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: UserWarning: No validation_data provided; splitting recent data into independent training and validation rows.
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_preview_fixes.py::test_high_cardinality_and_id
tests/test_preview_fixes.py::test_high_cardinality_and_id
tests/test_preview_fixes.py::test_high_cardinality_and_id
tests/test_preview_fixes.py::test_high_cardinality_and_id
tests/test_preview_fixes.py::test_high_cardinality_and_id
  /opt/pyvenv/lib/python3.13/site-packages/sklearn/metrics/_classification.py:1833: UndefinedMetricWarning: Precision is ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
    _warn_prf(average, modifier, f"{metric.capitalize()} is", result.shape[0])

tests/test_record_overlap.py::test_record_overlap_low_cardinality
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: UserWarning: Removed 1 overlapping validation rows
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_record_overlap.py::test_record_overlap_low_cardinality
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: UserWarning: Removed 60 overlapping validation rows
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_regression.py::test_regression_metric_rmse
tests/test_regression.py::test_recalibrate_skipped_for_regression
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: RuntimeWarning: NEXML stage failed - validation [retrain_recent]: ValueError: Independent recent training data required
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_v105.py::test_recommended_action_is_single_winner
tests/test_v105.py::test_lambda_source_flag
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: UserWarning: Removed 500 overlapping validation rows
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_v110.py::test_user_config_is_not_mutated
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: UserWarning: Removed 400 overlapping validation rows
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_v110.py::test_reference_score_only_from_holdout
tests/test_v110.py::test_reference_score_only_from_holdout
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: RuntimeWarning: NEXML stage failed - validation [label_cleanup]: ValueError: Independent recent training data required
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

tests/test_v110.py::test_reference_score_only_from_holdout
tests/test_v110.py::test_reference_score_only_from_holdout
  /mnt/data/b5/nexml-project/nexml/core/engine.py:135: RuntimeWarning: NEXML stage failed - validation [recalibrate]: ValueError: Independent recent training data required
    (retrain_X, val_X, removed, safe_validation, validation_reason, baseline_metric, baseline_ci, baseline_on_reference, baseline_on_training, lambda_source, validation_list) = self._validate_recovery(new_data, new_target, recent_labeled_data, recent_labeled_target, validation_data, validation_target, candidate_actions, overlap_policy, new_ids, recent_ids, validation_ids, cfg, reporter, _record, higher_better, metric_name)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
54 passed, 32 warnings in 38.84s

```
