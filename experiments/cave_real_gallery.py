"""M2 reduced reproduction: does cross-modal agreement survive gallery scale?

Koepke, Zverev, Ginosar & Efros (2026), "Back into Plato's Cave" (arXiv:
2604.18572), show that cross-modal alignment between independently trained
vision and language models looks strong on small retrieval galleries and
collapses as the gallery grows — the "1024-sample mirage". Their sharpened
claim: each modality gets *better* at organizing its own world while
fine-grained cross-modal agreement stays flat or falls.

This is the real-data companion to the lab's synthetic `gallery_size_mirage.py`.
Independently trained unimodal encoders (DINOv2-small for images, a
contra-bottleneck T5 for captions — deliberately NOT CLIP, whose contrastive
training would trivially align the modalities) run over Flickr8k, which
carries **five captions per image** and so has the many-to-many structure the
paper argues small curated benchmarks hide.

Measurement note, because it decides everything: DINOv2 and T5 have different
dimensionalities and no shared space, so "image retrieves caption" by dot
product is not defined. PRH and Cave therefore compare **kernels** — each
modality's own neighbour structure over the same items — via mutual-kNN
alignment. That is what is measured here.

Curves as the gallery grows:

- **mutual-kNN alignment at k=1** — the strictest reading: do the two
  modalities pick the *same* single nearest item?
- **mutual-kNN at k=10** — the tolerant reading.
- **captions averaged over all 5** — the many-to-many probe: does pooling a
  caption set rather than trusting one caption change the picture?
- **chance** — k/gallery. A falling curve only means something relative to
  this line.

Plus a descriptive within-modality diagnostic: how often the nearest
neighbour found in a subset is also the nearest neighbour in the full
gallery. This is *not* the paper's cross-model within-modality control. It
must rise to 1.0 when the subset becomes the full gallery and is retained
only to quantify how gallery density changes nearest-neighbour identity.

Data prep and extraction commands live in `docs/runbook.md`.

Run:
    python3 experiments/cave_real_gallery.py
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
    ACCENT,
    BLUE,
    INK,
    MUTED,
    TEAL,
    VIOLET,
    set_lab_style,
    style_axes,
    style_legend,
)
from repconvlab.preprocess import prepare_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="outputs/embeddings/cave_dinov2_small.npy")
    parser.add_argument("--captions", default="outputs/embeddings/cave_t5_captions.npy")
    parser.add_argument("--captions-per-image", type=int, default=5)
    parser.add_argument("--trials", type=int, default=8, help="random gallery draws per size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/cave_real_gallery")
    args = parser.parse_args()

    img_path, cap_path = Path(args.images), Path(args.captions)
    missing = [str(p) for p in (img_path, cap_path) if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing cached features:\n  " + "\n  ".join(missing) + "\n"
            "See docs/runbook.md for the Flickr8k download + extraction steps."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = prepare_features(np.load(img_path).astype(np.float64))
    captions = prepare_features(np.load(cap_path).astype(np.float64))
    per = args.captions_per_image
    n_images = images.shape[0]
    if captions.shape[0] != n_images * per:
        raise SystemExit(
            f"expected {n_images * per} captions for {n_images} images, got {captions.shape[0]}"
        )
    print(f"images {images.shape}  captions {captions.shape}  ({per} per image)")

    # Two caption views per image: the first caption alone, and the mean of
    # all five (the many-to-many probe).
    caption_single = captions[::per]
    caption_mean = captions.reshape(n_images, per, -1).mean(axis=1)
    caption_mean /= np.maximum(np.linalg.norm(caption_mean, axis=1, keepdims=True), 1e-12)

    sizes = [s for s in (32, 64, 128, 256, 512, 1024, 1500) if s <= n_images]
    rng = np.random.default_rng(args.seed)
    rows = []
    for size in sizes:
        acc = {
            key: []
            for key in (
                "k1_single",
                "k10_single",
                "k1_mean",
                "k10_mean",
                "img_subset_recall",
                "cap_subset_recall",
            )
        }
        trials = 1 if size == n_images else args.trials
        for _ in range(trials):
            idx = rng.choice(n_images, size=size, replace=False) if size < n_images else np.arange(n_images)
            img = images[idx]
            for label, caps in (("single", caption_single[idx]), ("mean", caption_mean[idx])):
                acc[f"k1_{label}"].append(_mutual_knn_overlap(img, caps, k=1))
                acc[f"k10_{label}"].append(_mutual_knn_overlap(img, caps, k=min(10, size - 1)))
            acc["img_subset_recall"].append(_subset_nn_recall(images, idx))
            acc["cap_subset_recall"].append(_subset_nn_recall(caption_single, idx))

        k10 = min(10, size - 1)
        rows.append(
            {
                "gallery": size,
                "k1_single": float(np.mean(acc["k1_single"])),
                "k10_single": float(np.mean(acc["k10_single"])),
                "k1_mean": float(np.mean(acc["k1_mean"])),
                "k10_mean": float(np.mean(acc["k10_mean"])),
                "chance_k1": 1.0 / (size - 1),
                "chance_k10": k10 / (size - 1),
                "image_subset_nn_recall": float(np.mean(acc["img_subset_recall"])),
                "caption_subset_nn_recall": float(np.mean(acc["cap_subset_recall"])),
            }
        )
        r = rows[-1]
        print(
            f"  gallery {size:>5}: k=1 {r['k1_single']:.4f} (chance {r['chance_k1']:.4f}, "
            f"{r['k1_single'] / r['chance_k1']:.1f}x)   "
            f"k=10 {r['k10_single']:.4f} (chance {r['chance_k10']:.4f}, "
            f"{r['k10_single'] / r['chance_k10']:.1f}x)"
        )

    csv_path = output_dir / "cave_real_gallery.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = output_dir / "cave_real_gallery.png"
    _plot(rows, fig_path)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {fig_path}")
    first, last = rows[0], rows[-1]
    print()
    print("The mirage, in one line:")
    print(
        f"  k=1 alignment falls {first['k1_single']:.4f} -> {last['k1_single']:.4f} "
        f"({first['k1_single'] / max(last['k1_single'], 1e-9):.1f}x) as the gallery grows "
        f"{first['gallery']}x -> {last['gallery']}."
    )
    print(
        f"  above-chance factor: {first['k1_single'] / first['chance_k1']:.1f}x at gallery "
        f"{first['gallery']}, {last['k1_single'] / last['chance_k1']:.1f}x at gallery {last['gallery']}."
    )
    print(
        f"  many-to-many probe (5-caption mean): k=1 {first['k1_mean']:.4f} -> {last['k1_mean']:.4f}"
    )
    print(
        f"  subset-to-full NN recall at the largest gallery (1.0 by construction): image "
        f"{last['image_subset_nn_recall']:.3f}, caption {last['caption_subset_nn_recall']:.3f}"
    )


def _mutual_knn_overlap(a: np.ndarray, b: np.ndarray, *, k: int) -> float:
    """PRH/Cave kernel alignment: do both modalities pick the same neighbours?

    Works across different dimensionalities because each modality's neighbour
    set is computed inside its own space; only the *item indices* are compared.
    """
    if k < 1:
        return float("nan")
    return float(np.mean([len(x & y) / k for x, y in zip(_knn_sets(a, k), _knn_sets(b, k))]))


def _knn_sets(features: np.ndarray, k: int) -> list[set[int]]:
    sim = features @ features.T
    np.fill_diagonal(sim, -np.inf)
    top = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    return [set(row.tolist()) for row in top]


def _subset_nn_recall(features: np.ndarray, idx: np.ndarray) -> float:
    """Fraction of subset top-1 neighbours that match the full-gallery top-1.

    This measures the effect of gallery density within one representation.
    It is not an independent within-modality model-agreement control.
    """
    subset = features[idx]
    sim = subset @ subset.T
    np.fill_diagonal(sim, -np.inf)
    local = idx[sim.argmax(axis=1)]

    full = features @ features[idx].T  # [all, subset]
    full[idx, np.arange(len(idx))] = -np.inf
    global_nn = full.argmax(axis=0)
    return float((local == global_nn).mean())


def _plot(rows: list[dict[str, float]], path: Path) -> None:
    set_lab_style()
    gallery = np.array([r["gallery"] for r in rows], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))

    ax = axes[0]
    ax.plot(gallery, [r["k1_single"] for r in rows], "s-", color=ACCENT, lw=1.8, label="mutual-kNN k=1 (strict)")
    ax.plot(gallery, [r["k10_single"] for r in rows], "o-", color=TEAL, lw=1.8, label="mutual-kNN k=10 (tolerant)")
    ax.plot(gallery, [r["k1_mean"] for r in rows], "^--", color=BLUE, lw=1.3, label="k=1, 5-caption mean")
    ax.plot(gallery, [r["chance_k1"] for r in rows], ":", color=MUTED, lw=1.2, label="chance k=1")
    ax.plot(gallery, [r["chance_k10"] for r in rows], "--", color=MUTED, lw=1.2, label="chance k=10")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("gallery size (images)")
    ax.set_ylabel("cross-modal kernel alignment")
    ax.set_title("Cross-modal agreement vs gallery scale", fontsize=11)
    legend = ax.legend(fontsize=8)
    style_axes(ax)
    style_legend(legend)

    ax = axes[1]
    ax.plot(gallery, [r["k1_single"] / r["chance_k1"] for r in rows], "s-", color=ACCENT, lw=1.8, label="k=1 / chance")
    ax.plot(gallery, [r["k10_single"] / r["chance_k10"] for r in rows], "o-", color=TEAL, lw=1.8, label="k=10 / chance")
    ax.set_xscale("log")
    ax.set_xlabel("gallery size (images)")
    ax.set_ylabel("alignment / chance")
    ax.set_title("Above-chance factor rises as the raw number falls", fontsize=11)
    style_axes(ax)

    # The subset diagnostic lives on its own scale (0-1) next to a ratio that
    # reaches ~46x. It is descriptive, not the paper's within-modality control.
    twin = ax.twinx()
    twin.plot(
        gallery,
        [r["image_subset_nn_recall"] for r in rows],
        "-",
        color=BLUE,
        lw=1.3,
        label="image subset-to-full NN recall",
    )
    twin.plot(
        gallery,
        [r["caption_subset_nn_recall"] for r in rows],
        "--",
        color=VIOLET,
        lw=1.3,
        label="caption subset-to-full NN recall",
    )
    twin.set_ylim(0, 1.08)
    twin.set_ylabel("subset-to-full NN recall")
    twin.grid(False)
    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + twin.get_legend_handles_labels()[1]
    legend = ax.legend(handles, labels, fontsize=7.5, loc="upper left")
    style_legend(legend)

    fig.suptitle(
        "Back into Plato's Cave on real data: DINOv2-small vs T5 captions (Flickr8k)",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
