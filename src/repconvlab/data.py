"""Synthetic representation generators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EmbeddingDataset:
    """Synthetic embeddings with known cluster labels."""

    embeddings: np.ndarray
    labels: np.ndarray


def make_clustered_embeddings(
    *,
    n_clusters: int = 8,
    points_per_cluster: int = 32,
    dim: int = 64,
    cluster_spread: float = 0.25,
    center_scale: float = 3.0,
    seed: int = 0,
) -> EmbeddingDataset:
    """Create clustered vectors with local neighborhoods and global structure.

    The generator is deliberately simple: cluster centers create coarse global
    structure, and Gaussian noise around each center creates local neighborhoods.
    """

    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")
    if points_per_cluster < 2:
        raise ValueError("points_per_cluster must be at least 2")
    if dim < 2:
        raise ValueError("dim must be at least 2")

    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim))
    centers = _l2_normalize(centers) * center_scale

    chunks = []
    labels = []
    for cluster_id, center in enumerate(centers):
        noise = rng.normal(scale=cluster_spread, size=(points_per_cluster, dim))
        chunks.append(center + noise)
        labels.extend([cluster_id] * points_per_cluster)

    embeddings = np.vstack(chunks).astype(np.float64)
    return EmbeddingDataset(embeddings=embeddings, labels=np.asarray(labels))


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)
