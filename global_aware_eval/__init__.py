"""Global-aware efficient evaluation via latent factor projection."""

from .metrics import compute_regression_metrics
from .pipeline import LatentFactorProjectionEvaluator
from .synthetic import SyntheticEvaluationData, generate_synthetic_dataset

__all__ = [
    "compute_regression_metrics",
    "LatentFactorProjectionEvaluator",
    "SyntheticEvaluationData",
    "generate_synthetic_dataset",
]
