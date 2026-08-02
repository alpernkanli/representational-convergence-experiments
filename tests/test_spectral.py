import numpy as np

from repconvlab.data import make_clustered_embeddings
from repconvlab.spectral import (
    covariance_eigenvalue_correlation,
    covariance_eigenvalues,
    graph_laplacian_alignment,
    spectral_overlap,
)
from repconvlab.transforms import (
    fourier_basis_change,
    local_noise,
    orthogonal_rotation,
)


def test_covariance_eigenvalues_invariant_to_rotation():
    x = make_clustered_embeddings(seed=0).embeddings
    y = orthogonal_rotation(x, seed=1)
    assert np.allclose(covariance_eigenvalues(x), covariance_eigenvalues(y))


def test_covariance_eigenvalue_correlation_high_under_basis_change():
    x = make_clustered_embeddings(seed=2).embeddings
    y = fourier_basis_change(x)
    assert covariance_eigenvalue_correlation(x, y) > 0.999


def test_spectral_overlap_high_under_basis_change():
    x = make_clustered_embeddings(seed=3).embeddings
    y = orthogonal_rotation(x, seed=3)
    assert spectral_overlap(x, y, k=8) > 0.999


def test_graph_laplacian_alignment_drops_under_local_noise():
    x = make_clustered_embeddings(seed=4).embeddings
    quiet = local_noise(x, noise_scale=0.05, seed=4)
    loud = local_noise(x, noise_scale=1.5, seed=4)
    assert graph_laplacian_alignment(x, quiet, k=10) > graph_laplacian_alignment(
        x, loud, k=10
    )
