"""Synthetic metric survival experiment.

Run with:
    python3 experiments/metric_survival_synthetic.py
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
    anisotropic_scaling,
    isotropic_scaling,
    local_noise,
    make_clustered_embeddings,
    metric_suite,
    nonlinear_warp,
    orthogonal_rotation,
)
from repconvlab.plot_style import metric_color, set_lab_style, style_axes, style_legend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/synthetic")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = make_clustered_embeddings(seed=args.seed)
    x = dataset.embeddings

    transforms = {
        "identity": x,
        "orthogonal_rotation": orthogonal_rotation(x, seed=args.seed),
        "isotropic_scaling": isotropic_scaling(x, scale=2.5),
        "anisotropic_scaling": anisotropic_scaling(x),
        "nonlinear_warp": nonlinear_warp(x),
        "local_noise": local_noise(x, noise_scale=0.45, seed=args.seed),
    }

    rows = []
    for transform_name, y in transforms.items():
        scores = metric_suite(x, y, k=args.k)
        rows.append({"transform": transform_name, **scores})

    csv_path = output_dir / "metric_survival.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_path = output_dir / "metric_survival.png"
    _plot(rows, plot_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    print()
    _print_table(rows)


def _plot(rows: list[dict[str, float | str]], path: Path) -> None:
    set_lab_style()
    metrics = [key for key in rows[0] if key != "transform"]
    labels = [str(row["transform"]) for row in rows]
    values = np.asarray([[float(row[metric]) for metric in metrics] for row in rows])

    fig, ax = plt.subplots(figsize=(10, 5))
    x_positions = np.arange(len(labels))
    width = 0.18
    offsets = (np.arange(len(metrics)) - (len(metrics) - 1) / 2) * width

    for idx, metric in enumerate(metrics):
        ax.bar(
            x_positions + offsets[idx],
            values[:, idx],
            width=width,
            label=metric,
            color=metric_color(metric, idx),
        )

    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("similarity score")
    ax.set_title("Metric survival under controlled transformations")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    legend = ax.legend(ncols=2, fontsize=8)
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
        cells = []
        for key in headers:
            value = row[key]
            cells.append(value if isinstance(value, str) else f"{value:.3f}")
        print(" | ".join(cells))


if __name__ == "__main__":
    main()
