import numpy as np

from repconvlab.data import make_clustered_embeddings
from repconvlab.metrics import distance_correlation, mutual_knn
from repconvlab.transforms import (
    fourier_basis_change,
    shuffle_global_keep_local,
    scramble_local_keep_global,
)


def test_shuffle_global_keeps_local_neighborhoods():
    dataset = make_clustered_embeddings(seed=11)
    x = dataset.embeddings
    y = shuffle_global_keep_local(x, dataset.labels, seed=11)

    # local survives; that's the contract of this transform.
    assert mutual_knn(x, y, k=10) > 0.6


def test_scramble_local_destroys_local_neighborhoods():
    dataset = make_clustered_embeddings(seed=12)
    x = dataset.embeddings
    y_scrambled = scramble_local_keep_global(x, dataset.labels, seed=12)
    y_shuffled = shuffle_global_keep_local(x, dataset.labels, seed=12)

    # scramble replaces within-cluster offsets with fresh noise, so local
    # neighborhoods should be more damaged than under shuffle (which keeps
    # offsets intact).
    assert mutual_knn(x, y_scrambled, k=10) < mutual_knn(x, y_shuffled, k=10)
    # global geometry is roughly preserved: cluster centers stay put.
    assert distance_correlation(x, y_scrambled) > 0.5


def test_fourier_basis_change_preserves_pairwise_distances():
    dataset = make_clustered_embeddings(seed=13, n_clusters=3, points_per_cluster=6)
    x = dataset.embeddings
    y = fourier_basis_change(x)

    dx = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    dy = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
    assert np.allclose(dx, dy, atol=1e-6)


def test_mutual_knn_cleanly_splits_local_vs_global():
    """The load-bearing contract of local_vs_global.py: mutual_knn is the
    only metric in the default panel that cleanly separates a local-kept
    transform from a local-destroyed transform on clustered synthetic data.
    """
    dataset = make_clustered_embeddings(
        n_clusters=8, points_per_cluster=32, dim=64, cluster_spread=0.25, seed=11
    )
    x = dataset.embeddings
    local_kept = shuffle_global_keep_local(x, dataset.labels, seed=11)
    global_kept = scramble_local_keep_global(x, dataset.labels, seed=11)

    knn_local = mutual_knn(x, local_kept, k=10)
    knn_global = mutual_knn(x, global_kept, k=10)

    # local_kept preserves within-cluster offsets, so kNN should remain high.
    assert knn_local > 0.7
    # global_kept replaces within-cluster offsets with fresh noise, so kNN
    # should drop substantially.
    assert knn_global < 0.5
    # And the split should be wide — this is the experiment's headline.
    assert knn_local - knn_global > 0.3


def test_distance_correlation_does_not_cleanly_split_local_vs_global():
    """Documents the Aristotelian finding (experiment-findings.md item 3):
    distance_correlation detects within/between bimodality, not global
    geometry per se. Both local_kept and global_kept transforms preserve
    enough bimodality that distance_corr stays moderately high on both,
    with a much narrower split than mutual_knn.

    The experiment's docstring previously claimed every metric fell into a
    clean "global-only / local-only / both" bucket; this test pins down why
    that framing was wrong, and prevents a future "let's clean up the
    docstring" pass from reinstating it without evidence.
    """
    dataset = make_clustered_embeddings(
        n_clusters=8, points_per_cluster=32, dim=64, cluster_spread=0.25, seed=11
    )
    x = dataset.embeddings
    local_kept = shuffle_global_keep_local(x, dataset.labels, seed=11)
    global_kept = scramble_local_keep_global(x, dataset.labels, seed=11)

    dc_local = distance_correlation(x, local_kept)
    dc_global = distance_correlation(x, global_kept)

    # Both stay non-trivial — the transforms preserve enough bimodality.
    assert dc_local > 0.6
    assert dc_global > 0.5
    # The split is narrow compared to mutual_knn (mutual_knn split is ~0.5;
    # distance_corr split is ~0.2). This guards the "doesn't cleanly split"
    # claim against a future refactor.
    assert dc_local - dc_global < 0.4
