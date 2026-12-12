"""Calibration metrics (exact ECE/Brier) and out-of-fold calibrators."""

from __future__ import annotations

from typing import Any

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Exact ECE: sum over equal-width bins of (acc - conf) * bin weight."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    if y_true.shape != y_prob.shape or y_true.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays of equal length")
    if y_prob.min() < 0.0 or y_prob.max() > 1.0 + 1e-12:
        raise ValueError("y_prob must lie in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-inclusive last bin so p == 1.0 lands in the top bin.
    bin_ids = np.minimum(np.digitize(y_prob, edges[1:-1], right=False), n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        weight = mask.sum() / y_prob.size
        accuracy = y_true[mask].mean()
        confidence = y_prob[mask].mean()
        ece += weight * abs(accuracy - confidence)
    return float(ece)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared difference between predicted prob and outcome."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    if y_true.shape != y_prob.shape or y_true.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays of equal length")
    return float(np.mean((y_prob - y_true) ** 2))


def fit_calibrator(
    probabilities: np.ndarray, y_true: np.ndarray, method: str = "isotonic"
) -> object:
    """Fit an out-of-fold probability calibrator.

    ``isotonic`` -> non-parametric monotonic mapping; ``platt`` -> logistic
    sigmoid on the logits. Returns an object with ``predict(prob) -> prob``.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(probabilities, y_true)
        return calibrator
    if method == "platt":
        from sklearn.linear_model import LogisticRegression

        logits = np.log(
            np.clip(probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - probabilities, 1e-6, 1 - 1e-6)
        ).reshape(-1, 1)
        calibrator = LogisticRegression(C=1e6, solver="lbfgs")
        calibrator.fit(logits, y_true)
        coef = float(np.asarray(calibrator.coef_).ravel()[0])
        intercept = float(np.asarray(calibrator.intercept_).ravel()[0])
        return _Platt(coef, intercept)
    raise ValueError(f"unknown calibration method: {method}")


class _Platt:
    """Logistic sigmoid over logits with a predict(prob) interface."""

    def __init__(self, coef: float, intercept: float) -> None:
        self._coef = coef
        self._intercept = intercept

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
        clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped))
        z = logits * self._coef + self._intercept
        return 1.0 / (1.0 + np.exp(-z))


def apply_calibrator(calibrator: Any, probabilities: np.ndarray) -> np.ndarray:
    """Map raw probabilities through a fitted calibrator."""
    result = calibrator.predict(np.asarray(probabilities, dtype=np.float64).ravel())
    return np.asarray(result, dtype=np.float64)
