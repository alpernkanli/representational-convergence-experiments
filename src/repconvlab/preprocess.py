"""Feature preparation helpers inspired by PRH and Cave pipelines."""

from __future__ import annotations

import numpy as np


def remove_outliers(x: np.ndarray, *, q: float = 0.95) -> np.ndarray:
    """Clip extreme feature values by an absolute-value quantile.

    PRH and Back into Plato's Cave both prepare features with outlier clipping
    before normalizing. This numpy version is intentionally small and CPU-safe.
    """

    if not 0 < q <= 1:
        raise ValueError("q must satisfy 0 < q <= 1")
    if q == 1:
        return x.copy()
    threshold = np.quantile(np.abs(x), q)
    return np.clip(x, -threshold, threshold)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize each row."""

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def prepare_features(
    x: np.ndarray,
    *,
    clip_quantile: float | None = 0.95,
    normalize: bool = True,
) -> np.ndarray:
    """Apply the default lab feature preparation pipeline."""

    y = np.asarray(x, dtype=np.float64)
    if clip_quantile is not None:
        y = remove_outliers(y, q=clip_quantile)
    if normalize:
        y = normalize_rows(y)
    return y
