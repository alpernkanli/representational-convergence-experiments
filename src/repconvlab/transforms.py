"""Representation transformations for invariant stress tests."""

from __future__ import annotations

import numpy as np


def orthogonal_rotation(x: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Apply a random orthogonal basis change."""

    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(x.shape[1], x.shape[1])))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    q = q * signs
    return x @ q


def isotropic_scaling(x: np.ndarray, *, scale: float = 2.5) -> np.ndarray:
    """Scale all dimensions equally."""

    return x * scale


def anisotropic_scaling(
    x: np.ndarray,
    *,
    min_scale: float = 0.25,
    max_scale: float = 3.0,
) -> np.ndarray:
    """Scale dimensions unequally, changing the metric geometry."""

    if min_scale <= 0 or max_scale <= 0:
        raise ValueError("scales must be positive")
    scales = np.linspace(min_scale, max_scale, x.shape[1])
    return x * scales


def nonlinear_warp(x: np.ndarray, *, strength: float = 0.35) -> np.ndarray:
    """Apply a smooth coordinate-wise nonlinear warp."""

    return x + strength * np.tanh(x)


def local_noise(x: np.ndarray, *, noise_scale: float = 0.4, seed: int = 0) -> np.ndarray:
    """Perturb each point independently."""

    rng = np.random.default_rng(seed)
    return x + rng.normal(scale=noise_scale, size=x.shape)


def fourier_basis_change(x: np.ndarray) -> np.ndarray:
    """Express each row in the real DCT-II basis.

    A real orthonormal basis change. Geometry is preserved (it is unitary on
    the row space), but coordinates look unrecognisable. The point is to make
    the gauge-freedom intuition executable: if a metric reports a different
    score after this, the metric is not basis-invariant.
    """

    d = x.shape[1]
    basis = _dct_ii_basis(d)
    return x @ basis.T


def shuffle_global_keep_local(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Reposition cluster centers but keep within-cluster geometry intact.

    Within-cluster offsets are preserved, so local neighborhoods of each point
    survive. Cluster centers are placed at fresh random locations, so global
    distances between clusters change. Useful for Experiment Class 2.
    """

    if x.shape[0] != labels.shape[0]:
        raise ValueError("x and labels must share n_samples")
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    unique = np.unique(labels)
    new_centers = rng.normal(size=(unique.shape[0], x.shape[1])) * 3.0
    for new_center, cluster_id in zip(new_centers, unique):
        mask = labels == cluster_id
        cluster = x[mask]
        offsets = cluster - cluster.mean(axis=0, keepdims=True)
        out[mask] = new_center + offsets
    return out


def scramble_local_keep_global(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = 0,
    cluster_jitter: float = 0.4,
) -> np.ndarray:
    """Keep cluster centers, scramble within-cluster offsets.

    Global geometry (cluster center configuration) is mostly preserved; local
    within-cluster neighborhoods are destroyed. Mirror image of
    shuffle_global_keep_local.
    """

    if x.shape[0] != labels.shape[0]:
        raise ValueError("x and labels must share n_samples")
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        cluster = x[mask]
        center = cluster.mean(axis=0, keepdims=True)
        replacement = rng.normal(scale=cluster_jitter, size=cluster.shape)
        out[mask] = center + replacement
    return out


def _dct_ii_basis(d: int) -> np.ndarray:
    n = np.arange(d)
    k = n[:, None]
    basis = np.cos(np.pi * (n + 0.5) * k / d)
    basis[0] *= 1.0 / np.sqrt(d)
    basis[1:] *= np.sqrt(2.0 / d)
    return basis
