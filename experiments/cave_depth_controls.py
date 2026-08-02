"""M2/M3 depth reproduction: independent controls and a calibrated model grid.

This is the finite local analogue of the two publication-scale gaps:

* M2: compare two independently trained encoders *within each modality* while
  the image/text gallery grows, alongside the cross-modal curves.
* M3: run the Aristotelian permutation calibration over a 2x2 vision/language
  model grid, rather than one hand-picked pair.

The data ceiling is still Flickr8k (1,500 images here), not WIT-1M.  The
calibrated grid uses 256 fixed items and K=200 permutations; the gallery
curves use all available items.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, VIOLET, set_lab_style, style_axes, style_legend
from repconvlab.preprocess import prepare_features


DEFAULTS = {
    "vision_small": "outputs/embeddings/cave_dinov2_small.npy",
    "vision_base": "outputs/embeddings/cave_dinov2_base.npy",
    "text_small": "outputs/embeddings/cave_t5_captions.npy",
    "text_base": "outputs/embeddings/cave_t5_base_captions.npy",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", default=value)
    parser.add_argument("--captions-per-image", type=int, default=5)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--calibration-points", type=int, default=256)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/cave_depth_controls")
    args = parser.parse_args()

    paths = {key: Path(getattr(args, key)) for key in DEFAULTS}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing depth caches:\n  " + "\n  ".join(missing) + "\n"
            "Extract DINOv2-base and contra-T5-base first; see docs/runbook.md."
        )

    arrays = {key: np.load(path).astype(np.float64) for key, path in paths.items()}
    n = arrays["vision_small"].shape[0]
    per = args.captions_per_image
    for key in ("vision_small", "vision_base"):
        if arrays[key].shape[0] != n:
            raise SystemExit(f"{key}: expected {n} images, got {arrays[key].shape[0]}")
    for key in ("text_small", "text_base"):
        if arrays[key].shape[0] != n * per:
            raise SystemExit(f"{key}: expected {n * per} captions, got {arrays[key].shape[0]}")

    reps = {
        "DINOv2-small": prepare_features(arrays["vision_small"]),
        "DINOv2-base": prepare_features(arrays["vision_base"]),
        "T5-small": _caption_means(arrays["text_small"], n, per),
        "T5-base": _caption_means(arrays["text_base"], n, per),
    }
    rng = np.random.default_rng(args.seed)
    gallery_rows = _gallery_sweep(reps, n=n, trials=args.trials, rng=rng)
    calibration_rows = _calibrated_grid(
        reps,
        n=min(args.calibration_points, n),
        permutations=args.permutations,
        rng=rng,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gallery_path = output_dir / "cave_depth_controls.csv"
    calibration_path = output_dir / "aristotelian_depth_sweep.csv"
    _write_csv(gallery_path, gallery_rows)
    _write_csv(calibration_path, calibration_rows)
    _plot_gallery(gallery_rows, output_dir / "cave_depth_controls.png")
    _plot_calibration(calibration_rows, output_dir / "aristotelian_depth_sweep.png")

    print(f"Wrote {gallery_path}")
    print(f"Wrote {calibration_path}")
    last = [row for row in gallery_rows if row["gallery"] == max(r["gallery"] for r in gallery_rows)]
    for row in last:
        print(f"{row['comparison']:<34} mKNN@10={row['mutual_knn']:.4f}")
    print("calibrated grid:")
    for row in calibration_rows:
        print(
            f"  {row['vision']} x {row['text']} {row['metric']:<12} "
            f"raw={row['raw']:.3f} gated={row['gated']:.3f} p={row['p_value']:.3f}"
        )


def _caption_means(captions: np.ndarray, n: int, per: int) -> np.ndarray:
    means = captions.reshape(n, per, -1).mean(axis=1)
    return prepare_features(means)


def _gallery_sweep(reps, *, n: int, trials: int, rng) -> list[dict[str, object]]:
    comparisons = (
        ("within-vision: small vs base", "DINOv2-small", "DINOv2-base", "within"),
        ("within-text: small vs base", "T5-small", "T5-base", "within"),
        ("cross-modal: small vs small", "DINOv2-small", "T5-small", "cross"),
        ("cross-modal: base vs base", "DINOv2-base", "T5-base", "cross"),
    )
    rows = []
    for size in (32, 64, 128, 256, 512, 1024, 1500):
        if size > n:
            continue
        draws = 1 if size == n else trials
        values = {name: [] for name, *_ in comparisons}
        k = min(10, size - 1)
        for _ in range(draws):
            idx = np.arange(n) if size == n else np.sort(rng.choice(n, size=size, replace=False))
            for name, left, right, _ in comparisons:
                values[name].append(_mutual_knn(reps[left][idx], reps[right][idx], k=k))
        for name, left, right, family in comparisons:
            rows.append(
                {
                    "gallery": size,
                    "k": k,
                    "comparison": name,
                    "family": family,
                    "left_model": left,
                    "right_model": right,
                    "mutual_knn": float(np.mean(values[name])),
                    "chance": k / (size - 1),
                    "trials": draws,
                }
            )
    return rows


def _calibrated_grid(reps, *, n: int, permutations: int, rng) -> list[dict[str, object]]:
    idx = np.sort(rng.choice(next(iter(reps.values())).shape[0], size=n, replace=False))
    rows = []
    for vision in ("DINOv2-small", "DINOv2-base"):
        for text in ("T5-small", "T5-base"):
            x, y = reps[vision][idx], reps[text][idx]
            raw_and_null = _grid_metric_nulls(x, y, permutations=permutations, rng=rng)
            for metric, family in (
                ("linear_cka", "global"),
                ("rsa_spearman", "global"),
                ("mutual_knn", "local"),
            ):
                raw, null = raw_and_null[metric]
                combined = np.sort(np.concatenate(([raw], null)))
                threshold = float(
                    combined[
                        max(
                            0,
                            min(
                                int(math.ceil(0.95 * (permutations + 1))) - 1,
                                permutations,
                            ),
                        )
                    ]
                )
                p_value = float((1 + np.sum(null >= raw)) / (permutations + 1))
                rows.append(
                    {
                        "vision": vision,
                        "text": text,
                        "metric": metric,
                        "family": family,
                        "n_points": n,
                        "raw": raw,
                        "null_mean": float(null.mean()),
                        "null_threshold_95": threshold,
                        "gated": max((raw - threshold) / max(1.0 - threshold, 1e-12), 0.0),
                        "p_value": p_value,
                        "permutations": permutations,
                    }
                )
    return rows


def _grid_metric_nulls(x: np.ndarray, y: np.ndarray, *, permutations: int, rng):
    """All three row-permutation nulls with shared precomputed structures."""

    raw_cka = _linear_cka(x, y)
    raw_rsa = _rsa_spearman(x, y)
    raw_knn = _mutual_knn(x, y, k=10)
    null_cka = np.empty(permutations)
    null_rsa = np.empty(permutations)
    null_knn = np.empty(permutations)

    # RSA distances/ranks and kNN graphs are invariant as unlabeled objects;
    # a row permutation only relabels their item indices.
    tri = np.triu_indices(x.shape[0], 1)
    dx = _distance_matrix(x)
    dy = _distance_matrix(y)
    rank_x = _rankdata(dx[tri])
    rank_x = rank_x - rank_x.mean()
    rank_y_matrix = np.zeros_like(dy)
    rank_y = _rankdata(dy[tri])
    rank_y_matrix[tri] = rank_y
    rank_y_matrix[(tri[1], tri[0])] = rank_y
    knn_x, knn_y = _knn(x, 10), _knn(y, 10)

    for j in range(permutations):
        perm = rng.permutation(x.shape[0])
        null_cka[j] = _linear_cka(x, y[perm])
        ry = rank_y_matrix[np.ix_(perm, perm)][tri]
        ry = ry - ry.mean()
        null_rsa[j] = float((rank_x @ ry) / max(np.linalg.norm(rank_x) * np.linalg.norm(ry), 1e-12))
        inverse = np.empty_like(perm)
        inverse[perm] = np.arange(len(perm))
        relabeled_y = inverse[knn_y[perm]]
        null_knn[j] = float(
            np.mean([
                np.intersect1d(left, right).size / 10
                for left, right in zip(knn_x, relabeled_y)
            ])
        )
    return {
        "linear_cka": (raw_cka, null_cka),
        "rsa_spearman": (raw_rsa, null_rsa),
        "mutual_knn": (raw_knn, null_knn),
    }


def _mutual_knn(a: np.ndarray, b: np.ndarray, *, k: int) -> float:
    ia, ib = _knn(a, k), _knn(b, k)
    return float(np.mean([(np.intersect1d(x, y).size / k) for x, y in zip(ia, ib)]))


def _knn(x: np.ndarray, k: int) -> np.ndarray:
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(0), y - y.mean(0)
    cross = np.linalg.norm(x.T @ y) ** 2
    denom = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(cross / max(denom, 1e-12))


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(x.size)
    return ranks


def _rsa_spearman(x: np.ndarray, y: np.ndarray) -> float:
    tri = np.triu_indices(x.shape[0], 1)
    dx = _distance_matrix(x)[tri]
    dy = _distance_matrix(y)[tri]
    rx, ry = _rankdata(dx), _rankdata(dy)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx @ ry) / max(np.linalg.norm(rx) * np.linalg.norm(ry), 1e-12))


def _distance_matrix(x: np.ndarray) -> np.ndarray:
    squared = np.sum(x * x, axis=1)
    return np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * (x @ x.T), 0))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_gallery(rows, path: Path) -> None:
    set_lab_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = {
        "within-vision: small vs base": (BLUE, "o-"),
        "within-text: small vs base": (VIOLET, "s-"),
        "cross-modal: small vs small": (ACCENT, "^-"),
        "cross-modal: base vs base": (TEAL, "d-"),
    }
    for name, (color, style) in styles.items():
        sub = [row for row in rows if row["comparison"] == name]
        ax.plot([r["gallery"] for r in sub], [r["mutual_knn"] for r in sub], style, color=color, lw=1.6, ms=4, label=name)
    ax.plot(
        [r["gallery"] for r in rows[::4]],
        [r["chance"] for r in rows[::4]],
        "--",
        color=MUTED,
        label="chance",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("gallery size")
    ax.set_ylabel("mutual-kNN@10")
    ax.set_title("Cave depth control: within-modality vs cross-modal agreement", color=INK)
    legend = ax.legend(fontsize=8)
    style_axes(ax)
    style_legend(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_calibration(rows, path: Path) -> None:
    set_lab_style()
    labels = [f"{r['vision'].split('-')[-1]}×{r['text'].split('-')[-1]}\n{r['metric']}" for r in rows]
    x = np.arange(len(rows))
    colors = [BLUE if r["family"] == "global" else ACCENT for r in rows]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - 0.18, [r["raw"] for r in rows], 0.36, color=colors, alpha=0.45, label="raw")
    ax.bar(x + 0.18, [r["gated"] for r in rows], 0.36, color=colors, label="calibrated")
    ax.scatter(x, [r["null_threshold_95"] for r in rows], marker="_", s=90, color=MUTED, label="null 95%")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("similarity")
    ax.set_ylim(0, 1)
    ax.set_title("Aristotelian depth sweep: 2×2 encoder grid, K=200", color=INK)
    legend = ax.legend(fontsize=8)
    style_axes(ax)
    style_legend(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
