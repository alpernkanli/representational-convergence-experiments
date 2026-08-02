"""Permutation null calibration for representation similarity metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


SimilarityFn = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class CalibrationResult:
    raw: float
    calibrated: float
    p_value: float
    tau: float
    mean_null: float
    std_null: float


def calibrate_permutation(
    x: np.ndarray,
    y: np.ndarray,
    sim_fn: SimilarityFn,
    *,
    permutations: int = 200,
    alpha: float = 0.05,
    max_score: float | None = 1.0,
    seed: int = 0,
) -> CalibrationResult:
    """Calibrate a similarity score against row-permutation nulls.

    This is the compact numpy analogue of the Aristotelian calibration idea:
    break row correspondences, estimate the null distribution, and report both
    raw and thresholded/calibrated scores.
    """

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")
    if permutations < 1:
        raise ValueError("permutations must be at least 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must satisfy 0 < alpha < 1")

    rng = np.random.default_rng(seed)
    raw = float(sim_fn(x, y))
    null = np.empty(permutations, dtype=np.float64)
    for idx in range(permutations):
        null[idx] = float(sim_fn(x, y[rng.permutation(y.shape[0])]))

    combined = np.sort(np.concatenate([[raw], null]))
    tau_idx = int(np.ceil((1.0 - alpha) * (permutations + 1))) - 1
    tau_idx = min(max(tau_idx, 0), permutations)
    tau = float(combined[tau_idx])
    p_value = float((1 + np.sum(null >= raw)) / (permutations + 1))

    if max_score is None:
        calibrated = max(raw - tau, 0.0)
    else:
        denom = max(max_score - tau, 1e-12)
        calibrated = min(max((raw - tau) / denom, 0.0), 1.0)

    return CalibrationResult(
        raw=raw,
        calibrated=float(calibrated),
        p_value=p_value,
        tau=tau,
        mean_null=float(np.mean(null)),
        std_null=float(np.std(null)),
    )


def calibrate_metric_suite(
    x: np.ndarray,
    y: np.ndarray,
    metrics: dict[str, SimilarityFn],
    *,
    permutations: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, CalibrationResult]:
    """Calibrate a panel of metrics with independent reproducible nulls."""

    return {
        name: calibrate_permutation(
            x,
            y,
            fn,
            permutations=permutations,
            alpha=alpha,
            seed=seed + idx,
        )
        for idx, (name, fn) in enumerate(metrics.items())
    }
