"""Small metric helpers for synthetic reconstruction experiments."""

from __future__ import annotations

import numpy as np


def compute_regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute a compact set of regression metrics on flattened arrays."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)

    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same shape")

    error = predicted - actual
    abs_error = np.abs(error)

    mae = float(np.mean(abs_error))
    rmse = float(np.sqrt(np.mean(error**2)))
    denom = np.maximum(np.abs(actual), 1e-8)
    mape = float(np.mean(abs_error / denom) * 100.0)

    actual_centered = actual - np.mean(actual)
    total_var = float(np.sum(actual_centered**2))
    if total_var <= 1e-12:
        r2 = float("nan")
    else:
        r2 = float(1.0 - np.sum(error**2) / total_var)

    if actual.size > 1:
        corr = float(np.corrcoef(actual, predicted)[0, 1])
    else:
        corr = float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "corr": corr,
    }
