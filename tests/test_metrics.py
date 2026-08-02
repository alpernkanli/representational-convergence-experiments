import numpy as np

from repconvlab.data import make_clustered_embeddings
from repconvlab.metrics import linear_cka, mutual_knn, paired_cosine
from repconvlab.transforms import anisotropic_scaling, local_noise, orthogonal_rotation


def test_rotation_preserves_cka_and_knn_more_than_paired_cosine():
    x = make_clustered_embeddings(seed=1).embeddings
    y = orthogonal_rotation(x, seed=2)

    assert linear_cka(x, y) > 0.99
    assert mutual_knn(x, y, k=10) > 0.99
    assert paired_cosine(x, y) < 0.5


def test_local_noise_degrades_neighborhoods():
    x = make_clustered_embeddings(seed=3).embeddings
    mildly_noisy = local_noise(x, noise_scale=0.05, seed=3)
    strongly_noisy = local_noise(x, noise_scale=1.5, seed=3)

    assert mutual_knn(x, mildly_noisy, k=10) > mutual_knn(x, strongly_noisy, k=10)


def test_anisotropic_scaling_changes_some_geometry_but_not_shape():
    x = make_clustered_embeddings(seed=4).embeddings
    y = anisotropic_scaling(x)

    assert y.shape == x.shape
    assert np.isfinite(linear_cka(x, y))
