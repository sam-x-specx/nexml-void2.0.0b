"""NEXML configuration."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class NEXMLConfig:
    task: Literal["classification", "regression"] = "classification"
    drift_alpha: float = 0.05
    effect_size_threshold: float = 0.10
    importance_weight: float = 0.4
    drift_weight: float = 0.4
    error_weight: float = 0.2
    cost_lambda: float = 0.05
    risk_lambda: float = 0.5
    validation_chunks: int = 5
    min_performance_gain: float = 0.005
    metric: str = ""

    auto_tune: bool = True
    # FFT drift only means something when rows are an ordered time series.
    # Off by default; enable it for time-ordered data.
    spectral_drift: bool = False
    bayesian_diagnosis: bool = True
    information_ranking: bool = True
    graph_root_cause: bool = True
    conformal_bounds: bool = True
    label_quality: bool = True

    def __post_init__(self):
        import math

        from nexml.validation.performance import metric_fn

        metric_fn(self.resolved_metric(), self.task)
        if not 0 < self.drift_alpha < 1:
            raise ValueError("drift_alpha must be between zero and one")
        for name in (
            "effect_size_threshold",
            "importance_weight",
            "drift_weight",
            "error_weight",
            "cost_lambda",
            "risk_lambda",
            "min_performance_gain",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if not isinstance(self.validation_chunks, int) or self.validation_chunks < 2:
            raise ValueError("validation_chunks must be >= 2")

    def resolved_metric(self) -> str:
        if self.metric:
            return self.metric
        return "f1" if self.task == "classification" else "mae"

    def higher_is_better(self) -> bool:
        """F1 is higher-better; MAE/RMSE are lower-better; R² is higher-better."""
        if self.task == "classification":
            return True
        return self.resolved_metric() in ("r2",)
