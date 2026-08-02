"""Bundling experiment: which metric family survives which transform?

Pulls together the spectral, geometric, and behavioral metric panels and runs
each through a permutation-null calibration. The point is to make one figure
that shows where spectral metrics and geometric metrics disagree, and where
the disagreement is robust to a row-permutation null rather than a numerical
artifact.

This experiment is the synthetic backbone for the spectral-vs-geometric blog
companion notebook. It is intentionally self-contained: synthetic data, six
transforms, seven metrics, one figure, one CSV.

Run:
    python3 experiments/spectral_vs_geometric.py
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections.abc import Callable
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
    calibrate_metric_suite,
    covariance_eigenvalue_correlation,
    distance_correlation,
    fourier_basis_change,
    graph_laplacian_alignment,
    linear_cka,
    make_clustered_embeddings,
    mutual_knn,
    nonlinear_warp,
    orthogonal_rotation,
    paired_cosine,
    scramble_local_keep_global,
    shuffle_global_keep_local,
    spectral_overlap,
)
from repconvlab.plot_style import (
    ACCENT,
    BLUE,
    INK,
    MUTED,
    ORANGE,
    RED,
    STONE,
    TEAL,
    VIOLET,
    set_lab_style,
    style_axes,
    style_legend,
)

GEOMETRIC = ("paired_cosine", "linear_cka", "distance_corr", "mutual_knn")
SPECTRAL = ("cov_eig_corr", "spectral_overlap", "laplacian_align")

FAMILY_COLORS = {"geometric": BLUE, "spectral": ORANGE}
METRIC_FAMILY = {name: "geometric" for name in GEOMETRIC} | {
    name: "spectral" for name in SPECTRAL
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/spectral_vs_geometric")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=200)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = make_clustered_embeddings(seed=args.seed)
    x = dataset.embeddings
    labels = dataset.labels

    conditions = _build_conditions(x, labels, seed=args.seed)
    metrics = _build_metrics(k=args.k)

    rows: list[dict[str, object]] = []
    for condition_name, y in conditions.items():
        calibrated = calibrate_metric_suite(
            x,
            y,
            metrics,
            permutations=args.permutations,
            seed=args.seed,
        )
        for metric_name, result in calibrated.items():
            rows.append(
                {
                    "condition": condition_name,
                    "metric": metric_name,
                    "family": METRIC_FAMILY[metric_name],
                    "raw": result.raw,
                    "calibrated": result.calibrated,
                    "p_value": result.p_value,
                    "tau": result.tau,
                    "mean_null": result.mean_null,
                    "std_null": result.std_null,
                }
            )

    csv_path = output_dir / "spectral_vs_geometric.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = output_dir / "spectral_vs_geometric.png"
    _plot_grid(rows, list(conditions), fig_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    print()
    _print_summary(rows, list(conditions))


def _build_conditions(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    return {
        # Gauge / basis changes — should be invisible to basis-invariant metrics
        # but lethal to coordinate-tied ones.
        "orthogonal_rotation": orthogonal_rotation(x, seed=seed),
        "dct_basis": fourier_basis_change(x),
        # Stretch the metric without rotating the basis — coordinates align,
        # spectrum and pairwise distances do not.
        "anisotropic_scaling": anisotropic_scaling(x),
        # Nonlinear coordinate-wise warp — geometry shifts, spectrum mostly
        # intact.
        "nonlinear_warp": nonlinear_warp(x),
        # Re-glue clusters: keeps local neighborhoods, breaks global layout.
        "shuffle_global_keep_local": shuffle_global_keep_local(x, labels, seed=seed),
        # Mirror image: keeps global layout, scrambles within-cluster structure.
        "scramble_local_keep_global": scramble_local_keep_global(
            x, labels, seed=seed
        ),
    }


def _build_metrics(*, k: int) -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    return {
        "paired_cosine": paired_cosine,
        "linear_cka": linear_cka,
        "distance_corr": distance_correlation,
        "mutual_knn": lambda a, b: mutual_knn(a, b, k=k),
        "cov_eig_corr": covariance_eigenvalue_correlation,
        "spectral_overlap": lambda a, b: spectral_overlap(a, b, k=8),
        "laplacian_align": lambda a, b: graph_laplacian_alignment(a, b, k=k),
    }


def _plot_grid(
    rows: list[dict[str, object]],
    condition_order: list[str],
    path: Path,
) -> None:
    set_lab_style()

    metric_order = list(GEOMETRIC) + list(SPECTRAL)
    by_condition: dict[str, dict[str, dict[str, float]]] = {c: {} for c in condition_order}
    for row in rows:
        cond = str(row["condition"])
        metric = str(row["metric"])
        by_condition[cond][metric] = {
            "raw": float(row["raw"]),
            "calibrated": float(row["calibrated"]),
        }

    n_cond = len(condition_order)
    ncols = 2
    nrows = (n_cond + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12, 3.3 * nrows),
        sharey=True,
    )
    axes = np.asarray(axes).reshape(-1)

    x_positions = np.arange(len(metric_order))
    width = 0.38

    for ax, condition_name in zip(axes, condition_order):
        scores = by_condition[condition_name]
        raw_values = np.array([scores[m]["raw"] for m in metric_order])
        cal_values = np.array([scores[m]["calibrated"] for m in metric_order])
        colors = [FAMILY_COLORS[METRIC_FAMILY[m]] for m in metric_order]

        ax.bar(
            x_positions - width / 2,
            raw_values,
            width=width,
            color=colors,
            edgecolor=INK,
            linewidth=0.5,
            label="raw",
        )
        ax.bar(
            x_positions + width / 2,
            cal_values,
            width=width,
            color=colors,
            alpha=0.45,
            edgecolor=INK,
            linewidth=0.5,
            hatch="//",
            label="calibrated",
        )
        ax.axhline(0.0, color=MUTED, linewidth=0.6)
        ax.set_ylim(-0.15, 1.1)
        ax.set_title(condition_name, color=INK, fontsize=11)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(metric_order, rotation=30, ha="right", fontsize=8)
        for tick_label, metric in zip(ax.get_xticklabels(), metric_order):
            tick_label.set_color(FAMILY_COLORS[METRIC_FAMILY[metric]])
        style_axes(ax)

    for ax in axes[n_cond:]:
        ax.set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS["geometric"], label="geometric"),
        plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS["spectral"], label="spectral"),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor=INK,
            label="raw",
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor=INK,
            hatch="//",
            label="calibrated (raw − τ permutation null)",
        ),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncols=4,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=9,
    )
    style_legend(legend)

    fig.suptitle(
        "Spectral vs geometric metrics under six transforms",
        color=INK,
        fontsize=13,
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _print_summary(
    rows: list[dict[str, object]],
    condition_order: list[str],
) -> None:
    print("Calibrated scores (raw → calibrated, p):")
    print()
    by_condition: dict[str, list[dict[str, object]]] = {c: [] for c in condition_order}
    for row in rows:
        by_condition[str(row["condition"])].append(row)
    for condition_name in condition_order:
        print(f"  {condition_name}")
        for row in by_condition[condition_name]:
            family = str(row["family"])
            tag = "G" if family == "geometric" else "S"
            print(
                f"    [{tag}] {row['metric']:>20s}  "
                f"raw={float(row['raw']):+.3f}  "
                f"cal={float(row['calibrated']):.3f}  "
                f"p={float(row['p_value']):.3f}"
            )
        print()


if __name__ == "__main__":
    main()
