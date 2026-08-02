import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from repconvlab.metrics import (
    distance_correlation,
    pairwise_distance_correlation,
)
from repconvlab.provenance import write_artifact_metadata
from repconvlab.spectral import (
    graph_laplacian_alignment,
    laplacian_spectrum_correlation,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_experiment(name: str):
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_exact_metric_names_match_legacy_aliases():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8))
    y = x + 0.1 * rng.normal(size=x.shape)
    assert pairwise_distance_correlation(x, y) == distance_correlation(x, y)
    assert laplacian_spectrum_correlation(x, y, k=5) == graph_laplacian_alignment(
        x, y, k=5
    )


def test_cave_subset_recall_is_not_a_constant_control():
    cave = _load_experiment("cave_real_gallery")
    x = np.arange(10, dtype=float)[:, None]
    subset = np.array([0, 3, 6, 9])
    assert cave._subset_nn_recall(x, np.arange(10)) == 1.0
    assert cave._subset_nn_recall(x, subset) < 1.0


def test_othello_game_split_has_no_trajectory_leakage_and_probe_uses_bias():
    othello = _load_experiment("othello_world_model")
    games = [("game", i) for i in range(10)]
    train, test = othello._split_games(games, train_fraction=0.8, seed=0)
    assert len(train) == 8
    assert len(test) == 2
    assert set(train).isdisjoint(test)

    weights = np.zeros((5, 6))
    weights[-1, 3:6] = [0.1, 0.7, -0.2]
    logits = othello._probe_square_logits(np.zeros(4), weights, 1)
    assert np.allclose(logits, [0.1, 0.7, -0.2])


def test_categorical_parent_is_leave_one_child_out():
    categorical = _load_experiment("categorical_geometry")
    hierarchy = {"parent": {"a": ["a"], "b": ["b"]}}
    concepts = {
        "parent/a": np.array([1.0, 0.0]),
        "parent/b": np.array([0.0, 1.0]),
        "__members__parent/a": np.array([[1.0, 0.0], [1.0, 0.0]]),
        "__members__parent/b": np.array([[0.0, 1.0], [0.0, 1.0]]),
    }
    rows = categorical._hierarchy_test(hierarchy, concepts)
    assert len(rows) == 2
    # If the child leaked into its parent mean this value would differ.
    assert np.isclose(rows[0][2], -1.0 / np.sqrt(2.0))


def test_same_local_period_power_can_have_different_readability():
    spectral = _load_experiment("spectral_readability_control")
    stable, rotating, labels = spectral.make_periodic_spaces(seed=0)
    stable_power = spectral.local_period_power(stable, period=10)
    rotating_power = spectral.local_period_power(rotating, period=10)
    stable_acc = spectral.heldout_block_probe_accuracy(
        stable, labels, period=10, train_blocks=15
    )
    rotating_acc = spectral.heldout_block_probe_accuracy(
        rotating, labels, period=10, train_blocks=15
    )
    assert stable_power > 0.98
    assert rotating_power > 0.98
    assert stable_acc > 0.9
    assert rotating_acc < 0.5


def test_real_smoke_requires_explicit_truncation():
    smoke = _load_experiment("real_embedding_smoke")
    x = np.zeros((4, 2))
    y = np.zeros((3, 2))
    with pytest.raises(ValueError, match="row mismatch"):
        smoke._align_samples(x, y)
    x2, y2 = smoke._align_samples(x, y, allow_truncate=True)
    assert x2.shape[0] == y2.shape[0] == 3


def test_provenance_sidecar_hashes_artifact_and_input(tmp_path):
    artifact = tmp_path / "features.npy"
    source = tmp_path / "prompts.txt"
    np.save(artifact, np.eye(3))
    source.write_text("one\ntwo\n")
    sidecar = write_artifact_metadata(
        artifact,
        kind="test",
        parameters={"seed": 0},
        inputs={"prompts": source},
    )
    data = json.loads(sidecar.read_text())
    assert data["schema_version"] == 1
    assert len(data["artifact"]["sha256"]) == 64
    assert len(data["inputs"]["prompts"]["sha256"]) == 64


def test_flickr_manifest_has_global_caption_indices(tmp_path, monkeypatch):
    prepare = _load_script("prepare_flickr8k")
    images = tmp_path / "images"
    images.mkdir()
    captions = tmp_path / "Flickr8k.token.txt"
    lines = []
    for filename in ("a.jpg", "b.jpg"):
        (images / filename).write_bytes(b"placeholder")
        lines.extend(
            f"{filename}#{caption_id}\t{filename} caption {caption_id}"
            for caption_id in range(5)
        )
    captions.write_text("\n".join(lines) + "\n")
    output = tmp_path / "prepared"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_flickr8k.py",
            "--images",
            str(images),
            "--captions",
            str(captions),
            "--output-dir",
            str(output),
        ],
    )
    prepare.main()
    with (output / "pairs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["caption_index"]) for row in rows] == list(range(10))
    assert [int(row["caption_id"]) for row in rows] == [0, 1, 2, 3, 4] * 2


def test_calendar_probe_finds_a_two_dimensional_cycle_across_durations():
    calendar = _load_experiment("multidimensional_calendar")
    labels = np.tile(np.arange(7), 7)
    durations = np.repeat(np.arange(1, 8), 7)
    angles = 2 * np.pi * labels / 7
    rng = np.random.default_rng(4)
    x = np.column_stack(
        [
            np.cos(angles),
            np.sin(angles),
            0.05 * durations,
            rng.normal(scale=0.01, size=len(labels)),
        ]
    )
    result = calendar._duration_heldout_circle_probe(x, labels, durations)
    assert result["circle_r2"] > 0.98
    assert result["circle_r2"] > result["rank1_circle_r2"] + 0.2
    assert result["phase_accuracy"] == 1.0


def test_calendar_token_position_uses_last_complete_match():
    calendar = _load_experiment("multidimensional_calendar")
    assert calendar._subsequence_end([1, 2, 3, 2, 3], [2, 3]) == 4


def test_convergent_evolution_period_lookup_uses_closest_frequency_bin():
    convergence = _load_experiment("convergent_evolution_cross_family")
    periods = np.array([2.0, 4.8, 10.2])
    power = np.array([0.1, 0.7, 0.3])
    assert convergence._period_power(periods, power, 5) == 0.7


def test_canonical_suite_has_exactly_ten_distinct_reproductions():
    suite = _load_script("reproduction_suite")
    assert len(suite.REPRODUCTIONS) == 10
    assert {item.id for item in suite.REPRODUCTIONS} == {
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
    }
    assert len({item.script for item in suite.REPRODUCTIONS}) == 10
    assert all(item.central_test and item.reduction for item in suite.REPRODUCTIONS)
