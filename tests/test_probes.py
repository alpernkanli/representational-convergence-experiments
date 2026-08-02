import numpy as np

from repconvlab.data import make_clustered_embeddings
from repconvlab.probes import (
    concept_direction,
    linear_probe_accuracy,
    subspace_principal_angles,
)
from repconvlab.transforms import orthogonal_rotation


def test_concept_direction_points_from_negative_to_positive():
    rng = np.random.default_rng(0)
    pos = rng.normal(loc=2.0, size=(32, 8))
    neg = rng.normal(loc=-2.0, size=(32, 8))
    x = np.vstack([pos, neg])
    labels = np.array([1] * 32 + [0] * 32)
    direction = concept_direction(x, labels)

    proj_pos = pos @ direction
    proj_neg = neg @ direction
    assert proj_pos.mean() > proj_neg.mean()


def test_linear_probe_recovers_simple_concept():
    dataset = make_clustered_embeddings(n_clusters=2, points_per_cluster=64, seed=5)
    result = linear_probe_accuracy(dataset.embeddings, dataset.labels, seed=5)
    assert result.accuracy > 0.95


def test_subspace_principal_angles_zero_under_rotation():
    x = make_clustered_embeddings(seed=6).embeddings
    y = orthogonal_rotation(x, seed=6)
    angles = subspace_principal_angles(x, y, k=4)
    assert np.all(angles < 1e-6)
