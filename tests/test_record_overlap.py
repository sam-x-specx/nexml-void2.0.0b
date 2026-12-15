import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from nexml import NEXML


def test_record_overlap_low_cardinality():
    x = pd.DataFrame({"x": np.tile([0, 1], 30)})
    y = x.x.to_numpy()
    engine = NEXML(DecisionTreeClassifier().fit(x, y)).fit(x, y, reference_ids=range(60))
    report = engine.analyze(x, y, overlap_policy="record", new_ids=range(59, 119), candidate_actions=[])
    assert report.metadata["overlapping_rows_removed"] == 1
    assert report.metadata["n_validation"] == 59
    assert report.metadata["validation_is_independent"]
    with pytest.raises(ValueError, match="unique"):
        engine.analyze(x, y, overlap_policy="record", new_ids=[100] * 60)
    with pytest.raises(ValueError, match="required"):
        engine.analyze(x, y, overlap_policy="record")
    report = engine.analyze(x, y, candidate_actions=[])
    assert not report.metadata["validation_is_independent"]
