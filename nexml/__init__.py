"""NEXML — Nonlinear Evolutionary eXtensible Mathematical Learning.

NEXML "Aegis"
Model-agnostic ML failure diagnosis, label quality analysis,
and validated recovery. Works for classification and regression.

Quickstart:
    >>> from nexml import NEXML
    >>> engine = NEXML(model=trained_model, task="classification")
    >>> engine.fit(reference_data=X_train, reference_target=y_train)
    >>> report = engine.analyze(
    ...     new_data=X_new, new_target=y_new,
    ...     recent_labeled_data=X_recent, recent_labeled_target=y_recent,
    ...     validation_data=X_val, validation_target=y_val,
    ... )
    >>> print(report.plain_english)
"""

from nexml.automl import AutoML, run
from nexml.benchmark import benchmark_models
from nexml.core.configuration import NEXMLConfig
from nexml.core.engine import NEXML

__version__ = "2.0.0b5"
__codename__ = "Void"
__author__ = "NEXML Research"
__license__ = "MIT"

__all__ = [
    "NEXML",
    "NEXMLConfig",
    "AutoML",
    "run",
    "benchmark_models",
    "__version__",
    "__codename__",
    "__author__",
    "__license__",
]
