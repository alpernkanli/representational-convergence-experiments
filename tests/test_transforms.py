import numpy as np
import pytest

from repconvlab.data import make_clustered_embeddings
from repconvlab.transforms import (
    anisotropic_scaling,
    isotropic_scaling,
    local_noise,
    nonlinear_warp,
    orthogonal_rotation,
)


@pytest.mark.parametrize(
    "transform",
    [
        lambda x: orthogonal_rotation(x, seed=0),
        lambda x: isotropic_scaling(x, scale=2.0),
        anisotropic_scaling,
        nonlinear_warp,
        lambda x: local_noise(x, seed=0),
    ],
)
def test_transforms_preserve_shape(transform):
    x = make_clustered_embeddings(seed=0).embeddings
    assert transform(x).shape == x.shape


def test_orthogonal_rotation_preserves_pairwise_distances():
    x = make_clustered_embeddings(seed=0, n_clusters=3, points_per_cluster=6).embeddings
    y = orthogonal_rotation(x, seed=0)

    dx = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    dy = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    assert np.allclose(dx, dy)
