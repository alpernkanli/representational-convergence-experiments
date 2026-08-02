import numpy as np

from repconvlab.alignment import best_layer_alignment
from repconvlab.calibration import calibrate_permutation
from repconvlab.clusters import best_jaccard_matches, jaccard
from repconvlab.metrics import linear_cka
from repconvlab.preprocess import prepare_features, remove_outliers


def test_remove_outliers_clips_extreme_values():
    x = np.asarray([[1.0, 2.0], [100.0, -100.0]])
    clipped = remove_outliers(x, q=0.5)

    assert np.max(np.abs(clipped)) < 100.0


def test_prepare_features_normalizes_rows():
    x = np.asarray([[3.0, 4.0], [1.0, 0.0]])
    prepared = prepare_features(x, clip_quantile=None)

    assert np.allclose(np.linalg.norm(prepared, axis=1), 1.0)


def test_calibration_detects_self_alignment():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 8))

    result = calibrate_permutation(
        x,
        x,
        linear_cka,
        permutations=20,
        seed=0,
    )

    assert result.raw > result.tau
    assert result.calibrated > 0.0


def test_best_layer_alignment_finds_matching_layer():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(24, 6))
    x = np.stack([rng.normal(size=(24, 6)), base], axis=1)
    y = np.stack([base, rng.normal(size=(24, 6))], axis=1)

    result = best_layer_alignment(x, y, linear_cka, clip_quantile=None)

    assert result.x_layer == 1
    assert result.y_layer == 0


def test_jaccard_cluster_helpers():
    assert jaccard([1, 2, 3], [2, 3, 4]) == 0.5

    scores = best_jaccard_matches(
        [[1, 2, 3], [10, 11]],
        [[1, 2], [9, 10, 11]],
    )
    assert np.allclose(scores, [2 / 3, 2 / 3])
