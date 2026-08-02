"""Back-into-the-Cave style gallery-size mirage.

This synthetic experiment isolates one idea from the blog post:
small retrieval galleries can make cross-modal convergence look stronger than
it is. If each broad semantic class has only a few candidates, "same class"
agreement is easily mistaken for "same exact instance" agreement. As the
gallery gets denser, the exact-pair agreement falls even though each modality
still retrieves sensible same-class neighbors.

Run:
    python3 experiments/gallery_size_mirage.py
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
    MUTED,
    series_color,
    set_lab_style,
    style_axes,
    style_legend,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/gallery_size_mirage")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--n-classes", type=int, default=32)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--class-signal", type=float, default=5.0)
    parser.add_argument("--detail-signal", type=float, default=0.75)
    parser.add_argument("--noise", type=float, default=0.08)
    parser.add_argument(
        "--items-per-class",
        default="2,4,8,16,32,64,128",
        help="comma-separated balanced gallery densities",
    )
    args = parser.parse_args()

    densities = _parse_densities(args.items_per_class)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image, text, labels = _make_paired_umwelten(
        n_classes=args.n_classes,
        max_items_per_class=max(densities),
        dim=args.dim,
        class_signal=args.class_signal,
        detail_signal=args.detail_signal,
        noise=args.noise,
        seed=args.seed,
    )

    rows = []
    for items_per_class in densities:
        idx = _balanced_prefix_indices(
            labels,
            n_classes=args.n_classes,
            items_per_class=items_per_class,
        )
        rows.append(
            _score_gallery(
                image[idx],
                text[idx],
                labels[idx],
                items_per_class=items_per_class,
            )
        )

    csv_path = output_dir / "gallery_size_mirage.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_path = output_dir / "gallery_size_mirage.png"
    _plot(rows, plot_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    print()
    _print_table(rows)
    print()
    print(
        "Interpretation: same-class retrieval stays high, while exact-pair "
        "agreement falls as each class gains more plausible alternatives."
    )


def _make_paired_umwelten(
    *,
    n_classes: int,
    max_items_per_class: int,
    dim: int,
    class_signal: float,
    detail_signal: float,
    noise: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create paired image/text views with shared classes but different details."""

    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if max_items_per_class < 2:
        raise ValueError("max_items_per_class must be at least 2")
    if dim < 2:
        raise ValueError("dim must be at least 2")

    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_classes), max_items_per_class)
    centers = _row_normalize(rng.normal(size=(n_classes, dim))) * class_signal

    n = labels.shape[0]
    image_details = rng.normal(size=(n, dim))
    text_details = rng.normal(size=(n, dim))

    image = centers[labels] + detail_signal * image_details
    text = centers[labels] + detail_signal * text_details
    image += rng.normal(scale=noise, size=image.shape)
    text += rng.normal(scale=noise, size=text.shape)

    return image.astype(np.float64), text.astype(np.float64), labels


def _balanced_prefix_indices(
    labels: np.ndarray,
    *,
    n_classes: int,
    items_per_class: int,
) -> np.ndarray:
    """Take the first m examples from each class to form a balanced gallery."""

    chunks = []
    for class_id in range(n_classes):
        class_idx = np.flatnonzero(labels == class_id)
        if items_per_class > class_idx.shape[0]:
            raise ValueError("items_per_class exceeds generated gallery size")
        chunks.append(class_idx[:items_per_class])
    return np.concatenate(chunks)


def _score_gallery(
    image: np.ndarray,
    text: np.ndarray,
    labels: np.ndarray,
    *,
    items_per_class: int,
) -> dict[str, float | int]:
    n = image.shape[0]
    image_to_text = _top1_indices(image, text)
    text_to_image = _top1_indices(text, image)
    image_to_image = _top1_indices(image, image, exclude_self=True)
    text_to_text = _top1_indices(text, text, exclude_self=True)
    arange = np.arange(n)

    return {
        "items_per_class": items_per_class,
        "gallery_size": n,
        "same_class_alternatives": items_per_class - 1,
        "image_to_text_exact_top1": float(np.mean(image_to_text == arange)),
        "mutual_exact_top1": float(
            np.mean((image_to_text == arange) & (text_to_image == arange))
        ),
        "image_to_text_same_class_top1": float(
            np.mean(labels[image_to_text] == labels)
        ),
        "image_within_modality_same_class_top1": float(
            np.mean(labels[image_to_image] == labels)
        ),
        "text_within_modality_same_class_top1": float(
            np.mean(labels[text_to_text] == labels)
        ),
        "exact_chance_within_class": 1.0 / items_per_class,
    }


def _top1_indices(
    queries: np.ndarray,
    bank: np.ndarray,
    *,
    exclude_self: bool = False,
) -> np.ndarray:
    sims = _row_normalize(queries) @ _row_normalize(bank).T
    if exclude_self:
        if queries.shape[0] != bank.shape[0]:
            raise ValueError("exclude_self requires matching row counts")
        np.fill_diagonal(sims, -np.inf)
    return np.argmax(sims, axis=1)


def _plot(rows: list[dict[str, float | int]], path: Path) -> None:
    set_lab_style()
    gallery_sizes = np.asarray([int(row["gallery_size"]) for row in rows])
    series = {
        "exact image->text": "image_to_text_exact_top1",
        "mutual exact": "mutual_exact_top1",
        "same-class image->text": "image_to_text_same_class_top1",
        "image same-class NN": "image_within_modality_same_class_top1",
        "text same-class NN": "text_within_modality_same_class_top1",
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, (label, key) in enumerate(series.items()):
        values = [float(row[key]) for row in rows]
        ax.plot(
            gallery_sizes,
            values,
            marker="o",
            linewidth=2.2,
            label=label,
            color=series_color(label, idx),
        )

    chance = [float(row["exact_chance_within_class"]) for row in rows]
    ax.plot(
        gallery_sizes,
        chance,
        linestyle="--",
        linewidth=1.8,
        color=MUTED,
        label="1 / class density",
    )

    ax.set_xscale("log", base=2)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("gallery size")
    ax.set_ylabel("top-1 agreement")
    ax.set_title("The small-gallery mirage: category agreement is not instance agreement")
    style_axes(ax, grid_axis="both")
    legend = ax.legend(fontsize=8)
    style_legend(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _print_table(rows: list[dict[str, float | int]]) -> None:
    headers = list(rows[0].keys())
    print(" | ".join(headers))
    print(" | ".join(["---"] * len(headers)))
    for row in rows:
        cells = []
        for key in headers:
            value = row[key]
            cells.append(str(value) if isinstance(value, int) else f"{value:.3f}")
        print(" | ".join(cells))


def _parse_densities(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("provide at least one density")
    if any(value < 2 for value in values):
        raise ValueError("densities must be at least 2")
    return sorted(set(values))


def _row_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


if __name__ == "__main__":
    main()
