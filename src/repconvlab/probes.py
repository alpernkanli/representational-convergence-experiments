"""Linear probes and concept-direction estimation.

This is the smallest possible bridge to the Linear Representation Hypothesis:
given labels (binary, multi-class, or a concept-pair contrast), how well does
a linear function recover the concept from embeddings?

The goal is not state-of-the-art probing. It is a controlled measurement:
- concept_direction: the difference-of-means direction for a binary concept.
- linear_probe_accuracy: ridge-regularized closed-form linear classifier.
- subspace_principal_angles: how aligned two concept subspaces are across
  representations (an LRH-style basis-invariant comparison).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProbeResult:
    accuracy: float
    weights: np.ndarray
    bias: float


def concept_direction(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    positive: int = 1,
    negative: int = 0,
    normalize: bool = True,
) -> np.ndarray:
    """Mean-difference concept direction for a binary contrast."""

    if x.shape[0] != labels.shape[0]:
        raise ValueError("x and labels must share n_samples")
    pos_mask = labels == positive
    neg_mask = labels == negative
    if not pos_mask.any() or not neg_mask.any():
        raise ValueError("both positive and negative classes must be present")
    direction = x[pos_mask].mean(axis=0) - x[neg_mask].mean(axis=0)
    if normalize:
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            return direction
        direction = direction / norm
    return direction


def linear_probe_accuracy(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    train_fraction: float = 0.7,
    ridge: float = 1e-3,
    seed: int = 0,
) -> ProbeResult:
    """Train a ridge-regularized linear classifier and report held-out accuracy.

    Closed-form, no external deps. Works for binary {0, 1} labels by default.
    """

    if x.shape[0] != labels.shape[0]:
        raise ValueError("x and labels must share n_samples")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must satisfy 0 < f < 1")

    rng = np.random.default_rng(seed)
    n = x.shape[0]
    perm = rng.permutation(n)
    split = int(round(train_fraction * n))
    train_idx, test_idx = perm[:split], perm[split:]
    if test_idx.size == 0:
        raise ValueError("train_fraction leaves no held-out samples")

    x_train = x[train_idx]
    y_train = labels[train_idx].astype(np.float64) * 2.0 - 1.0
    x_test = x[test_idx]
    y_test = labels[test_idx]

    mean = x_train.mean(axis=0)
    xc = x_train - mean
    d = xc.shape[1]
    a = xc.T @ xc + ridge * np.eye(d)
    w = np.linalg.solve(a, xc.T @ y_train)
    b = float(y_train.mean() - mean @ w)

    preds = (x_test @ w + b) > 0.0
    acc = float(np.mean(preds == (y_test > 0)))
    return ProbeResult(accuracy=acc, weights=w, bias=b)


def subspace_principal_angles(
    x: np.ndarray,
    y: np.ndarray,
    *,
    k: int = 4,
) -> np.ndarray:
    """Principal angles (radians) between leading sample-Gram subspaces.

    Operates on the centered sample Gram matrices (n x n) so the score is
    invariant to an orthogonal change of basis on either side. Small angles
    mean the two representations explain the same patterns of variance across
    samples, regardless of how their coordinates are arranged.
    """

    if k < 1:
        raise ValueError("k must be at least 1")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must share n_samples")
    qx = _top_k_gram_left(x, k=k)
    qy = _top_k_gram_left(y, k=k)
    k_eff = min(qx.shape[1], qy.shape[1])
    s = np.linalg.svd(qx[:, :k_eff].T @ qy[:, :k_eff], compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.arccos(s)


def _top_k_gram_left(x: np.ndarray, *, k: int) -> np.ndarray:
    z = x - x.mean(axis=0, keepdims=True)
    u, _, _ = np.linalg.svd(z, full_matrices=False)
    keep = min(k, u.shape[1])
    return u[:, :keep]
