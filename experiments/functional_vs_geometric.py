"""Experiment Class 3: can task decodability agree while geometry diverges?

Build two spaces on the same point set:
  - geometric_twin: orthogonal rotation only (same relational geometry)
  - label_twin: same class labels, but instances are re-drawn around new class
    centres, preserving easy task decoding but not instance identity.

We measure geometric agreement, instance-retrieval agreement, held-out probe
accuracy, and held-out probe-prediction agreement. This is deliberately a
limited synthetic result: shared decodability is one notion of task behavior,
not proof that two trained networks implement the same function.

Run:
    python3 experiments/functional_vs_geometric.py
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np

from repconvlab import (
    distance_correlation,
    linear_cka,
    linear_probe_accuracy,
    make_clustered_embeddings,
    mutual_knn,
    orthogonal_rotation,
    paired_cosine,
    retrieval_rank_agreement,
    self_retrieval_consistency,
    topk_retrieval_overlap,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/functional_vs_geometric")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = make_clustered_embeddings(seed=args.seed)
    x = dataset.embeddings
    labels = dataset.labels

    geometric_twin = orthogonal_rotation(x, seed=args.seed)
    label_twin = _label_twin(labels, dim=x.shape[1], seed=args.seed + 1)

    binary_labels = (labels >= labels.max() // 2).astype(int)

    rows = []
    for condition_name, y in [
        ("geometric_twin", geometric_twin),
        ("label_twin", label_twin),
    ]:
        rows.append(_score(x, y, binary_labels, name=condition_name, k=args.k))

    csv_path = output_dir / "functional_vs_geometric.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {csv_path}")
    print()
    _print_table(rows)
    print()
    print("Interpretation: the geometric_twin should preserve relational metrics.")
    print(
        "The label_twin should retain held-out task decoding and prediction agreement"
    )
    print(
        "while instance-neighbour and retrieval agreement drop. CKA may remain high"
    )
    print(
        "because shared class structure is itself geometry; this is not full functional equivalence."
    )


def _label_twin(labels: np.ndarray, *, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    unique = np.unique(labels)
    centers = rng.normal(size=(unique.shape[0], dim)) * 5.0
    out = np.empty((labels.shape[0], dim), dtype=np.float64)
    for new_center, cluster_id in zip(centers, unique):
        mask = labels == cluster_id
        offsets = rng.normal(scale=0.25, size=(int(mask.sum()), dim))
        out[mask] = new_center + offsets
    return out


def _score(
    x: np.ndarray,
    y: np.ndarray,
    binary_labels: np.ndarray,
    *,
    name: str,
    k: int,
) -> dict[str, float | str]:
    probe_x = linear_probe_accuracy(x, binary_labels, seed=0)
    probe_y = linear_probe_accuracy(y, binary_labels, seed=0)
    geometric = {
        "paired_cosine": float(paired_cosine(x, y)),
        "linear_cka": float(linear_cka(x, y)),
        "distance_corr": float(distance_correlation(x, y)),
    }
    behavioral = {
        "mutual_knn": float(mutual_knn(x, y, k=k)),
        "self_retrieval": float(self_retrieval_consistency(x, y, k=k)),
        "topk_retrieval": float(
            topk_retrieval_overlap(x, x, y, y, k=k)
        ),
        "rank_agreement": float(
            retrieval_rank_agreement(x, x, y, y, k=min(50, x.shape[0] - 1))
        ),
        "probe_acc_x": float(probe_x.accuracy),
        "probe_acc_y": float(probe_y.accuracy),
        "probe_prediction_agreement": _probe_prediction_agreement(
            x, y, binary_labels, probe_x, probe_y, seed=0
        ),
    }
    return {"condition": name, **geometric, **behavioral}


def _probe_prediction_agreement(
    x: np.ndarray,
    y: np.ndarray,
    labels: np.ndarray,
    probe_x,
    probe_y,
    *,
    train_fraction: float = 0.7,
    seed: int = 0,
) -> float:
    """Agreement of independently fitted probes on their shared held-out rows."""

    rng = np.random.default_rng(seed)
    perm = rng.permutation(labels.shape[0])
    split = int(round(train_fraction * labels.shape[0]))
    test_idx = perm[split:]
    pred_x = x[test_idx] @ probe_x.weights + probe_x.bias > 0.0
    pred_y = y[test_idx] @ probe_y.weights + probe_y.bias > 0.0
    return float(np.mean(pred_x == pred_y))


def _print_table(rows: list[dict[str, float | str]]) -> None:
    headers = list(rows[0].keys())
    print(" | ".join(headers))
    print(" | ".join(["---"] * len(headers)))
    for row in rows:
        cells = [v if isinstance(v, str) else f"{v:.3f}" for v in row.values()]
        print(" | ".join(cells))


if __name__ == "__main__":
    main()
