"""Make the gauge-freedom intuition executable.

Apply two real orthonormal basis changes (random rotation, DCT-II) to a
representation. A basis-invariant metric should report ~1.0. A coordinate-tied
metric should collapse.

Run:
    python3 experiments/basis_change_invariance.py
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
    fourier_basis_change,
    graph_laplacian_alignment,
    linear_cka,
    make_clustered_embeddings,
    mutual_knn,
    orthogonal_rotation,
    paired_cosine,
    spectral_overlap,
)
from repconvlab.plot_style import metric_color, set_lab_style, style_axes, style_legend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/basis_change")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = make_clustered_embeddings(seed=args.seed).embeddings

    conditions = {
        "random_orthogonal": orthogonal_rotation(x, seed=args.seed),
        "dct_basis": fourier_basis_change(x),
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
        rows.append({"basis_change": condition_name, **scores})

    csv_path = output_dir / "basis_change_invariance.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _plot(rows, output_dir / "basis_change_invariance.png")

    print(f"Wrote {csv_path}")
    print()
    _print_table(rows)
    print()
    print("Interpretation: scores near 1.0 mean the metric is basis-invariant.")
    print("paired_cosine should collapse; the rest should stay near 1.0.")


def _plot(rows: list[dict[str, float | str]], path: Path) -> None:
    set_lab_style()
    metric_names = [k for k in rows[0] if k != "basis_change"]
    labels = [str(row["basis_change"]) for row in rows]
    values = np.asarray(
        [[float(row[name]) for name in metric_names] for row in rows]
    )

    fig, ax = plt.subplots(figsize=(11, 5))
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
    ax.set_title("Basis-change invariance: which metrics survive a gauge change?")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=10, ha="right")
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
