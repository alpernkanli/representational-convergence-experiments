"""Plot the real-model spectral-vs-geometric panel.

Visual companion to ``experiments/spectral_vs_geometric.py`` (synthetic), but on
real same-family model pairs. This script does **not** load any model or
recompute any metric: it reads the calibrated CSVs already written by
``real_embedding_smoke.py --calibrate`` and renders one raw-vs-calibrated bar
panel per pair, using the same family colours as the synthetic figure.

The point it makes: the synthetic row-blindness finding replicates on real
hidden states. ``cov_eig_corr`` and ``laplacian_align`` (eigenvalue-summary,
row-invariant by construction) calibrate to ~0 against a row-permutation null,
while the geometric metrics keep usable paired-row signal after the null.

Honest scope note: the real smoke run computed the two eigenvalue-summary
spectral metrics but NOT ``spectral_overlap`` (the row-sensitive spectral metric
that *survives* in the synthetic panel). So this figure shows the collapse half
of the spectral story; the surviving spectral metric lives only in the synthetic
panel.

Run:
    python3 experiments/plot_real_spectral_vs_geometric.py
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

from repconvlab.plot_style import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    set_lab_style,
    style_axes,
    style_legend,
)

GEOMETRIC = ("linear_cka", "distance_corr", "mutual_knn")
SPECTRAL = ("cov_eig_corr", "laplacian_align")
METRIC_ORDER = list(GEOMETRIC) + list(SPECTRAL)
FAMILY_COLORS = {"geometric": BLUE, "spectral": ORANGE}
METRIC_FAMILY = {m: "geometric" for m in GEOMETRIC} | {
    m: "spectral" for m in SPECTRAL
}

# (csv path, panel title) — same-family real pairs from real_embedding_smoke.py
PAIRS = (
    ("outputs/real/qwen35_last_layer_calibrated.csv", "Qwen3.5  4B vs 9B"),
    ("outputs/real/t5_last_layer_calibrated.csv", "contra-bottleneck T5  small vs base"),
)


def _read_pair(path: str) -> dict[str, object]:
    with open(path, newline="") as f:
        row = next(csv.DictReader(f))
    metrics = {
        m: {
            "raw": float(row[m]),
            "calibrated": float(row.get(f"{m}_calibrated", "nan")),
        }
        for m in METRIC_ORDER
    }
    return {
        "metrics": metrics,
        "n": int(row["n_points"]),
        "x_dim": int(row["x_dim"]),
        "y_dim": int(row["y_dim"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", default="outputs/real/spectral_vs_geometric_real.png"
    )
    args = parser.parse_args()

    set_lab_style()
    pairs = [(_read_pair(path), title) for path, title in PAIRS]

    fig, axes = plt.subplots(1, len(pairs), figsize=(11, 4.4), sharey=True)
    axes = np.atleast_1d(axes)

    x_pos = np.arange(len(METRIC_ORDER))
    width = 0.38

    for ax, (data, title) in zip(axes, pairs):
        scores = data["metrics"]
        raw = np.array([scores[m]["raw"] for m in METRIC_ORDER])
        cal = np.array([scores[m]["calibrated"] for m in METRIC_ORDER])
        colors = [FAMILY_COLORS[METRIC_FAMILY[m]] for m in METRIC_ORDER]

        ax.bar(
            x_pos - width / 2,
            raw,
            width=width,
            color=colors,
            edgecolor=INK,
            linewidth=0.5,
            label="raw",
        )
        ax.bar(
            x_pos + width / 2,
            cal,
            width=width,
            color=colors,
            alpha=0.45,
            edgecolor=INK,
            linewidth=0.5,
            hatch="//",
            label="calibrated",
        )
        ax.axhline(0.0, color=MUTED, linewidth=0.6)
        ax.set_ylim(-0.15, 1.12)
        ax.set_title(
            f"{title}\nlast layer · n={data['n']} · {data['x_dim']}-d vs {data['y_dim']}-d",
            color=INK,
            fontsize=10,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(METRIC_ORDER, rotation=30, ha="right", fontsize=8)
        for tick_label, metric in zip(ax.get_xticklabels(), METRIC_ORDER):
            tick_label.set_color(FAMILY_COLORS[METRIC_FAMILY[metric]])
        for xi, metric in zip(x_pos, METRIC_ORDER):
            r = scores[metric]["raw"]
            c = scores[metric]["calibrated"]
            ax.text(xi - width / 2, r + 0.02, f"{r:.2f}", ha="center", va="bottom", fontsize=7, color=MUTED)
            ax.text(xi + width / 2, max(c, 0.0) + 0.02, f"{c:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        style_axes(ax)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="geometric"),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="spectral"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, label="raw"),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor=INK,
            hatch="//",
            label="calibrated (raw − row-permutation null)",
        ),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncols=4,
        bbox_to_anchor=(0.5, -0.06),
        fontsize=9,
    )
    style_legend(legend)

    fig.suptitle(
        "Spectral vs geometric metrics on real same-family pairs",
        color=INK,
        fontsize=13,
        y=1.03,
    )
    fig.text(
        0.5,
        0.965,
        "geometric agreement survives the null; eigenvalue-spectral agreement collapses to ~0",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {out}")
    for data, title in pairs:
        print(
            f"\n{title}  (n={data['n']}, {data['x_dim']}-d vs {data['y_dim']}-d)"
        )
        for metric in METRIC_ORDER:
            s = data["metrics"][metric]
            tag = "G" if METRIC_FAMILY[metric] == "geometric" else "S"
            print(
                f"  [{tag}] {metric:>16s}  raw={s['raw']:.3f}  cal={s['calibrated']:.3f}"
            )


if __name__ == "__main__":
    main()
