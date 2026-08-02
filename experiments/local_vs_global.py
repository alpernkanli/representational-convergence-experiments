"""Experiment Class 2: local vs global structure decoupled.

Build a clustered space, then construct two contrived neighbours:
  - local_kept:  cluster centers moved, within-cluster offsets preserved
                 (local neighborhoods survive, global geometry changes)
  - global_kept: cluster centers preserved, within-cluster offsets scrambled
                 (global geometry survives, local neighborhoods destroyed)

The original hypothesis was that every metric falls into one of three groups:
"global-only" rates local_kept low and global_kept high, "local-only" rates
the opposite, and "both" drops on both. What the data actually says (see also
the experiment's own CSV output items 3-5):

  - ``mutual_knn`` cleanly splits the regimes: ~0.83 on local_kept,
    ~0.31 on global_kept. **This is the only metric in the default panel that
    does so cleanly.**
  - ``distance_corr`` stays ~0.92 on local_kept and ~0.70 on global_kept — it
    does NOT split. It measures within/between bimodality, which survives both
    transforms here.
  - ``laplacian_align`` stays near 1.0 on both — saturated on clean clustered
    synthetic data; not a discriminator in this regime.
  - ``linear_cka`` moves only modestly (~0.94 vs ~0.79).
  - ``paired_cosine`` is coordinate-bound and irrelevant here.

So the honest read of this experiment is: "the local-vs-global decoupling
exposes that most metrics in common use do *not* cleanly separate local from
global structure on clustered data — only mutual kNN does." That is the
Aristotelian finding, and it is the load-bearing claim the test suite protects
(``tests/test_local_vs_global_transforms.py``).

Run:
    python3 experiments/local_vs_global.py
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repconvlab import (
    covariance_eigenvalue_correlation,
    distance_correlation,
    graph_laplacian_alignment,
    linear_cka,
    make_clustered_embeddings,
    mutual_knn,
    paired_cosine,
    shuffle_global_keep_local,
    spectral_overlap,
    scramble_local_keep_global,
)
from repconvlab.plot_style import metric_color, set_lab_style, style_axes, style_legend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/local_vs_global")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = make_clustered_embeddings(
        n_clusters=8,
        points_per_cluster=32,
        dim=64,
        cluster_spread=0.25,
        seed=args.seed,
    )
    x = dataset.embeddings
    labels = dataset.labels

    conditions = {
        "identity": x,
        "local_kept_global_changed": shuffle_global_keep_local(x, labels, seed=args.seed),
        "global_kept_local_changed": scramble_local_keep_global(x, labels, seed=args.seed),
    }

    metrics = {
        "paired_cosine": paired_cosine,
        "linear_cka": linear_cka,
        "mutual_knn": lambda a, b: mutual_knn(a, b, k=args.k),
        "distance_corr": distance_correlation,
        "cov_eig_corr": covariance_eigenvalue_correlation,
        "spectral_overlap": lambda a, b: spectral_overlap(a, b, k=8),
        "laplacian_align": lambda a, b: graph_laplacian_alignment(a, b, k=args.k),
    }

    rows = []
    for condition_name, y in conditions.items():
        scores = {name: float(fn(x, y)) for name, fn in metrics.items()}
        rows.append({"condition": condition_name, **scores})

    csv_path = output_dir / "local_vs_global.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _plot(rows, output_dir / "local_vs_global.png")

    print(f"Wrote {csv_path}")
    print()
    _print_table(rows)


def _plot(rows: list[dict[str, float | str]], path: Path) -> None:
    set_lab_style()
    metric_names = [k for k in rows[0] if k != "condition"]
    labels = [str(row["condition"]) for row in rows]
    values = np.asarray(
        [[float(row[name]) for name in metric_names] for row in rows]
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    x_positions = np.arange(len(labels))
    width = 0.11
    offsets = (np.arange(len(metric_names)) - (len(metric_names) - 1) / 2) * width

    for idx, name in enumerate(metric_names):
        ax.bar(
            x_positions + offsets[idx],
            values[:, idx],
            width=width,
            label=name,
            color=metric_color(name, idx),
        )

    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("similarity score")
    ax.set_title("Which metrics rate local-only vs global-only changes?")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    legend = ax.legend(ncols=4, fontsize=8)
    style_axes(ax)
    style_legend(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _print_table(rows: list[dict[str, float | str]]) -> None:
    headers = list(rows[0].keys())
    print(" | ".join(headers))
    print(" | ".join(["---"] * len(headers)))
    for row in rows:
        cells = [v if isinstance(v, str) else f"{v:.3f}" for v in row.values()]
        print(" | ".join(cells))


if __name__ == "__main__":
    main()
