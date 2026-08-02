"""Similarity metrics that encode different notions of invariance."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def paired_cosine(x: np.ndarray, y: np.ndarray) -> float:
    """Mean cosine similarity between paired rows."""

    _check_same_shape(x, y)
    x_norm = _row_normalize(x)
    y_norm = _row_normalize(y)
    return float(np.mean(np.sum(x_norm * y_norm, axis=1)))


def mutual_knn(x: np.ndarray, y: np.ndarray, *, k: int = 10) -> float:
    """Average overlap of k-nearest-neighbor sets in two spaces."""

    _check_same_rows(x, y)
    if not 0 < k < x.shape[0]:
        raise ValueError("k must satisfy 0 < k < n_samples")

    x_knn = _knn_indices(x, k=k)
    y_knn = _knn_indices(y, k=k)

    overlaps = []
    for a, b in zip(x_knn, y_knn):
        overlaps.append(len(set(a.tolist()).intersection(b.tolist())) / k)
    return float(np.mean(overlaps))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear centered kernel alignment.

    This compares centered covariance/Gram structure and is invariant to
    orthogonal basis changes and isotropic scaling.
    """

    _check_same_rows(x, y)
    x_centered = x - x.mean(axis=0, keepdims=True)
    y_centered = y - y.mean(axis=0, keepdims=True)
    cross = y_centered.T @ x_centered
    numerator = np.linalg.norm(cross, ord="fro") ** 2
    denom = np.linalg.norm(x_centered.T @ x_centered, ord="fro")
    denom *= np.linalg.norm(y_centered.T @ y_centered, ord="fro")
    return float(numerator / max(denom, 1e-12))


def pairwise_distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation between upper-triangle pairwise distance matrices.

    This is an RSA/Mantel-style distance-matrix correlation. It is not
    Székely's distance correlation statistic.
    """

    _check_same_rows(x, y)
    dx = _pairwise_distances(x)
    dy = _pairwise_distances(y)
    tri = np.triu_indices(x.shape[0], k=1)
    vx = dx[tri]
    vy = dy[tri]
    if np.std(vx) < 1e-12 or np.std(vy) < 1e-12:
        return 0.0
    return float(np.corrcoef(vx, vy)[0, 1])


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Backward-compatible alias for :func:`pairwise_distance_correlation`."""

    return pairwise_distance_correlation(x, y)


def metric_suite(x: np.ndarray, y: np.ndarray, *, k: int = 10) -> dict[str, float]:
    """Run the default metric panel.

    Includes one coordinate-aligned metric (paired cosine), one centered-Gram
    metric (linear CKA), one local relational metric (mutual kNN), one pairwise
    distance metric (distance correlation), and two spectral metrics from
    :mod:`repconvlab.spectral`.
    """

    from .spectral import covariance_eigenvalue_correlation, graph_laplacian_alignment

    return {
        "paired_cosine": paired_cosine(x, y),
        "linear_cka": linear_cka(x, y),
        "mutual_knn": mutual_knn(x, y, k=k),
        "distance_corr": pairwise_distance_correlation(x, y),
        "cov_eig_corr": covariance_eigenvalue_correlation(x, y),
        "laplacian_align": graph_laplacian_alignment(x, y, k=k),
    }


def metric_functions(*, k: int = 10) -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    """Return callables for the default metric panel."""

    from .spectral import covariance_eigenvalue_correlation, graph_laplacian_alignment

    return {
        "paired_cosine": paired_cosine,
        "linear_cka": linear_cka,
        "mutual_knn": lambda x, y: mutual_knn(x, y, k=k),
        "distance_corr": pairwise_distance_correlation,
        "cov_eig_corr": covariance_eigenvalue_correlation,
        "laplacian_align": lambda x, y: graph_laplacian_alignment(x, y, k=k),
    }


def _check_same_rows(x: np.ndarray, y: np.ndarray) -> None:
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("embeddings must be rank-2 arrays")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"embedding row counts must match, got {x.shape[0]} and {y.shape[0]}"
        )


def _check_same_shape(x: np.ndarray, y: np.ndarray) -> None:
    _check_same_rows(x, y)
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            f"embedding dimensions must match, got {x.shape[1]} and {y.shape[1]}"
        )


def _row_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _knn_indices(x: np.ndarray, *, k: int) -> np.ndarray:
    z = _row_normalize(x)
    sim = z @ z.T
    np.fill_diagonal(sim, -np.inf)
    return np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    sq = np.sum(x * x, axis=1, keepdims=True)
    dist_sq = np.maximum(sq + sq.T - 2 * (x @ x.T), 0.0)
    return np.sqrt(dist_sq)
