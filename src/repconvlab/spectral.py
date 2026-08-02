"""Spectral metrics: covariance eigenstructure, graph Laplacian alignment.

These are basis-invariant by construction. They answer a different question
than CKA or kNN: do the two representations share the same spectral fingerprint
regardless of how the coordinates are arranged?
"""

from __future__ import annotations

import numpy as np

from .metrics import _knn_indices


def covariance_eigenvalues(x: np.ndarray, *, center: bool = True) -> np.ndarray:
    """Return sorted (descending) eigenvalues of the sample covariance."""

    if x.ndim != 2:
        raise ValueError("expected a [n, d] matrix")
    z = x - x.mean(axis=0, keepdims=True) if center else x
    cov = z.T @ z / max(z.shape[0] - 1, 1)
    vals = np.linalg.eigvalsh(cov)
    return np.sort(vals)[::-1]


def covariance_eigenvalue_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of the top-k sorted covariance eigenvalues.

    Basis-invariant: rotating either space leaves the spectrum unchanged.
    Different from CKA in that this ignores eigenvector alignment entirely.
    """

    sx = covariance_eigenvalues(x)
    sy = covariance_eigenvalues(y)
    k = min(sx.shape[0], sy.shape[0])
    if k < 2:
        return 1.0
    sx = sx[:k]
    sy = sy[:k]
    if np.std(sx) < 1e-12 or np.std(sy) < 1e-12:
        return 0.0
    return float(np.corrcoef(sx, sy)[0, 1])


def spectral_overlap(x: np.ndarray, y: np.ndarray, *, k: int = 8) -> float:
    """Squared canonical correlations between top-k sample-Gram subspaces.

    Operates on the centered sample Gram matrices (n x n) rather than the
    coordinate covariances (d x d). That makes the metric basis-invariant on
    both sides: an orthogonal change of either coordinate system leaves the
    score unchanged. Concretely: 1.0 means the two top-k principal patterns
    of variance across samples coincide; 0.0 means they are orthogonal.
    """

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("expected [n, d] matrices")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must share n_samples")
    if k < 1:
        raise ValueError("k must be at least 1")
    ux = _top_k_gram_eigvecs(x, k=k)
    uy = _top_k_gram_eigvecs(y, k=k)
    k_eff = min(ux.shape[1], uy.shape[1])
    if k_eff == 0:
        return 0.0
    s = np.linalg.svd(ux[:, :k_eff].T @ uy[:, :k_eff], compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0) ** 2))


def laplacian_spectrum_correlation(
    x: np.ndarray,
    y: np.ndarray,
    *,
    k: int = 10,
    n_eigs: int = 8,
) -> float:
    """Correlate the bottom eigenvalue spectra of kNN graph Laplacians.

    Builds a symmetric kNN graph in each space, computes the smallest non-trivial
    eigenvalues of the normalized Laplacian, and reports Pearson correlation.
    It compares spectral shape only: it does not compare eigenvectors and
    isospectral non-identical graphs can score 1.0.
    """

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must share n_samples")
    if n_eigs < 2:
        raise ValueError("n_eigs must be at least 2")

    lx = _laplacian_spectrum(x, k=k, n_eigs=n_eigs)
    ly = _laplacian_spectrum(y, k=k, n_eigs=n_eigs)
    if np.std(lx) < 1e-12 or np.std(ly) < 1e-12:
        return 0.0
    return float(np.corrcoef(lx, ly)[0, 1])


def graph_laplacian_alignment(
    x: np.ndarray,
    y: np.ndarray,
    *,
    k: int = 10,
    n_eigs: int = 8,
) -> float:
    """Backward-compatible alias for :func:`laplacian_spectrum_correlation`."""

    return laplacian_spectrum_correlation(x, y, k=k, n_eigs=n_eigs)


def _top_k_gram_eigvecs(x: np.ndarray, *, k: int) -> np.ndarray:
    z = x - x.mean(axis=0, keepdims=True)
    gram = z @ z.T
    gram = (gram + gram.T) / 2.0
    vals, vecs = np.linalg.eigh(gram)
    order = np.argsort(vals)[::-1]
    keep = min(k, vecs.shape[1])
    return vecs[:, order[:keep]]


def _laplacian_spectrum(x: np.ndarray, *, k: int, n_eigs: int) -> np.ndarray:
    n = x.shape[0]
    if not 0 < k < n:
        raise ValueError("k must satisfy 0 < k < n_samples")
    knn = _knn_indices(x, k=k)
    adj = np.zeros((n, n), dtype=np.float64)
    rows = np.repeat(np.arange(n), k)
    adj[rows, knn.reshape(-1)] = 1.0
    adj = np.maximum(adj, adj.T)
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    lap = np.eye(n) - (deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :])
    vals = np.linalg.eigvalsh((lap + lap.T) / 2.0)
    vals = np.sort(vals)
    return vals[1 : 1 + n_eigs]
