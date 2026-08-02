from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _load(relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_depth_contract_has_exactly_ten_paper_rows():
    suite = _load("scripts/depth_reproduction_suite.py")
    assert [item.id for item in suite.DEPTH] == [
        "M1",
        "M2",
        "M3",
        "µ1",
        "µ2",
        "µ3",
        "µ4",
        "µ5",
        "µ6",
        "µ7",
    ]


def test_ideal_simplex_passes_all_three_polytope_diagnostics():
    categorical = _load("experiments/categorical_contextual_depth.py")
    # Four centered tetrahedron vertices: equal distances/equal angles and
    # full k-1 effective dimension.
    simplex = np.array(
        [
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
        ],
        dtype=float,
    )
    metrics = categorical._simplex_metrics(simplex)
    assert np.isclose(metrics["spread_ratio"], 1.0)
    assert np.isclose(metrics["distance_cv"], 0.0)
    assert np.isclose(metrics["simplex_gram_error"], 0.0)


def test_fast_calibration_null_relabels_rows_instead_of_recomputing_geometry():
    cave = _load("experiments/cave_depth_controls.py")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(48, 12))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    result = cave._grid_metric_nulls(
        x,
        x.copy(),
        permutations=20,
        rng=np.random.default_rng(1),
    )
    raw_knn, null_knn = result["mutual_knn"]
    raw_rsa, null_rsa = result["rsa_spearman"]
    assert np.isclose(raw_knn, 1.0)
    assert np.isclose(raw_rsa, 1.0)
    assert float(null_knn.mean()) < raw_knn
    assert float(null_rsa.mean()) < raw_rsa


def test_clock_basis_has_matched_rows_and_expected_dimensions():
    patching = _load("experiments/clock_arithmetic_patching.py")
    values = np.arange(7)
    clock = patching._number_basis(values, include_linear=False, periods=(2, 5, 10, 100))
    helix = patching._number_basis(values, include_linear=True, periods=(2, 5, 10, 100))
    assert clock.shape == (7, 8)
    assert helix.shape == (7, 9)
    assert np.allclose(
        patching._basis_row(3, "clock_only"),
        patching._number_basis([3], include_linear=False, periods=(2, 5, 10, 100))[0],
    )
