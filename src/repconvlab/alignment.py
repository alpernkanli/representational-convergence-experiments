"""Layerwise alignment helpers inspired by the PRH measurement pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .preprocess import prepare_features


LayerMetric = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class LayerAlignment:
    score: float
    x_layer: int
    y_layer: int
    matrix: np.ndarray


def as_layers(x: np.ndarray) -> list[np.ndarray]:
    """Convert [n,d] or [n,l,d] arrays to a list of layer matrices."""

    if x.ndim == 2:
        return [x]
    if x.ndim == 3:
        return [x[:, layer, :] for layer in range(x.shape[1])]
    raise ValueError(f"expected [n,d] or [n,l,d], got shape {x.shape}")


def best_layer_alignment(
    x: np.ndarray,
    y: np.ndarray,
    metric: LayerMetric,
    *,
    clip_quantile: float | None = 0.95,
    normalize: bool = True,
) -> LayerAlignment:
    """Find the best layer pair under a metric.

    This adopts the PRH structure without inheriting the full CUDA/data stack.
    """

    x_layers = as_layers(x)
    y_layers = as_layers(y)
    matrix = np.empty((len(x_layers), len(y_layers)), dtype=np.float64)

    best_score = -np.inf
    best_pair = (0, 0)
    for i, x_layer in enumerate(x_layers):
        x_prepared = prepare_features(
            x_layer, clip_quantile=clip_quantile, normalize=normalize
        )
        for j, y_layer in enumerate(y_layers):
            y_prepared = prepare_features(
                y_layer, clip_quantile=clip_quantile, normalize=normalize
            )
            score = float(metric(x_prepared, y_prepared))
            matrix[i, j] = score
            if score > best_score:
                best_score = score
                best_pair = (i, j)

    return LayerAlignment(
        score=float(best_score),
        x_layer=best_pair[0],
        y_layer=best_pair[1],
        matrix=matrix,
    )
