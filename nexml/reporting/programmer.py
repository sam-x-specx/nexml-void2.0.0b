def programmer_advice(report):
    advice = []

    def add(where, change):
        advice.append(dict(where=where, change=change))

    for q in report.diagnosis.get("quality_issues", []):
        add(
            "Preprocessing: " + q["feature"],
            "Fit training-only imputation and reuse at inference."
            if q["issue"] == "missing_value_increase"
            else "Review category schema; handle unknown categories.",
        )
    for f in report.diagnosis.get("top_features", []):
        add(
            "Feature engineering: " + f["feature"],
            "Investigate upstream distributions, units and transformations.",
        )
    if report.diagnosis.get("label_quality", {}).get("n_suspects", 0):
        add("Annotation pipeline", "Manually review suspected labels.")
    if not report.metadata.get("validation_is_independent"):
        add("NEXML.analyze / data splitting", "Provide disjoint labeled training and validation rows.")
    if report.recommended_action:
        add(
            "Model training", "Evaluate " + report.recommended_action["action"] + " on an untouched test set."
        )
    else:
        add("Deployment", "Keep current model until sufficient evidence supports recovery.")
    return advice
