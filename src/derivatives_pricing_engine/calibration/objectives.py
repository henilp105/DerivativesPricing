"""Calibration objectives for model-to-market fitting.

Implements weighted RMSE for model calibration loss functions.
"""

from __future__ import annotations

import numpy as np


def weighted_rmse(observed: np.ndarray, predicted: np.ndarray, weights: np.ndarray | None = None) -> float:
    if observed.shape != predicted.shape:
        raise ValueError("observed and predicted must have identical shapes")

    err2 = (observed - predicted) ** 2
    if weights is None:
        return float(np.sqrt(np.mean(err2)))

    if weights.shape != observed.shape:
        raise ValueError("weights must have identical shape to observed")

    total_w = float(np.sum(weights))
    if total_w <= 0:
        raise ValueError("sum of weights must be positive")

    return float(np.sqrt(np.sum(weights * err2) / total_w))
