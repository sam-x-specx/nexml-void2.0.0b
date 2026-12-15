NEXML 2.0.0b3 — Reliability test report
Scope: updated 2.0.0b2 source and six-page improvement report. This is a beta, not production certification.
Results: 50 passed, 0 failed, 32 warnings, 20.71 seconds. Python 3.13; pandas 2.2.3; scikit-learn 1.8.0. Command: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -vv -W error::DeprecationWarning.
Changes: record-aware overlap with explicit globally stable IDs; conservative feature matching remains default. Input validation, detection, diagnosis and recovery validation extracted from analyze(). Trailing whitespace and simple semicolon statements cleaned. New regression test verifies identical features with distinct IDs, shared IDs, missing IDs and duplicate IDs.
Limitations: Ruff installation failed (network/DNS unavailable); lint count not verified. Record mode relies on truthful IDs; group-level provenance is not implemented. Full pandas 4 and Python matrix, security/dependency audits, performance comparisons, external scientific validation and remote CI were not run. Warnings remain, including expected rejection of recovery without independent recent data. The 26 external adversarial probes were not all independently reproduced. No claim of complete defect elimination.

Executed tests:
- tests/test_automl.py::test_low_code_workflow
- tests/test_leakage_and_metrics.py::test_pca_reconstruction_error_nonzero_on_shifted_data
- tests/test_leakage_and_metrics.py::test_eigenvalue_stability_bounded
- tests/test_leakage_and_metrics.py::test_auto_tuner_avoids_degenerate_zero_lambdas
- tests/test_leakage_and_metrics.py::test_independent_validation_no_perfect_scores
- tests/test_leakage_and_metrics.py::test_validation_is_independent_flag
- tests/test_new_features.py::test_metric_validation
- tests/test_new_features.py::test_fdr
- tests/test_new_features.py::test_bootstrap_point
- tests/test_new_features.py::test_benchmark
- tests/test_nexml.py::test_spectral_drift_detects_periodic_change
- tests/test_nexml.py::test_bayesian_probabilities_sum_to_one
- tests/test_nexml.py::test_graph_root_cause_pagerank
- tests/test_nexml.py::test_calculus_derivative_and_integral
- tests/test_nexml.py::test_pca_reconstruction_error_zero_when_identical
- tests/test_nexml.py::test_conformal_bootstrap
- tests/test_nexml.py::test_label_noise_detection
- tests/test_nexml.py::test_end_to_end_classification
- tests/test_nexml.py::test_spectral_entropy_bounds
- tests/test_preview_fixes.py::test_single_class
- tests/test_preview_fixes.py::test_bad_analysis_inputs
- tests/test_preview_fixes.py::test_impossible_group_split
- tests/test_preview_fixes.py::test_high_cardinality_and_id
- tests/test_record_overlap.py::test_record_overlap_low_cardinality
- tests/test_regression.py::test_stability_risk_regression_normalized
- tests/test_regression.py::test_bootstrap_mae_ci
- tests/test_regression.py::test_end_to_end_regression
- tests/test_regression.py::test_regression_metric_rmse
- tests/test_regression.py::test_recalibrate_skipped_for_regression
- tests/test_v103_fixes.py::test_auto_tuner_returns_defaults_when_all_gains_negative
- tests/test_v103_fixes.py::test_eigenvalue_stability_never_exceeds_two
- tests/test_v103_fixes.py::test_label_cleanup_actually_drops_rows
- tests/test_v103_fixes.py::test_segment_specific_handling_creates_segment_model
- tests/test_v105.py::test_chunked_stability_produces_nonzero_risk
- tests/test_v105.py::test_recommended_action_is_single_winner
- tests/test_v105.py::test_lambda_source_flag
- tests/test_v105.py::test_recommended_action_property
- tests/test_v110.py::test_binary_f1_scores_positive_class
- tests/test_v110.py::test_multiclass_and_odd_labels_use_weighted
- tests/test_v110.py::test_regression_metrics_untouched
- tests/test_v110.py::test_paired_gain_ci_direction
- tests/test_v110.py::test_gain_ci_crossing_zero_blocks_acceptance
- tests/test_v110.py::test_label_shift_detection
- tests/test_v110.py::test_noise_detector_flags_confident_disagreements
- tests/test_v110.py::test_user_config_is_not_mutated
- tests/test_v110.py::test_reference_score_only_from_holdout
- tests/test_v110.py::test_bounded_metric_risk_not_inflated_by_tiny_baseline
- tests/test_v110.py::test_paired_risk_penalises_chunks_worse_than_baseline
- tests/test_v110.py::test_comparison_gain_scale_for_error_metrics
- tests/test_v110.py::test_regression_noise_detector_does_not_flag_fixed_fraction
