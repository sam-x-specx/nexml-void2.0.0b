from sklearn.datasets import load_iris

from nexml import run


def test_low_code_workflow(tmp_path):
    data = load_iris(as_frame=True).frame
    result = run(data, "target", a=3, cv=2, tune=False)
    assert len(result.top_results_) == 3
    assert 0 <= result.test_metrics_["accuracy"] <= 1
    assert len(result.predict(data.drop(columns="target").head())) == 5
    result.export(tmp_path)
    assert (tmp_path / "model.joblib").exists()
