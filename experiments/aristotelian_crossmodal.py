"""M3 reduced reproduction: calibrated global vs local cross-modal agreement.

The Aristotelian paper reports that permutation calibration removes much of
the apparent agreement from global measures while local neighbourhood
agreement remains significant. This script tests that split directly on the
lab's independent Flickr8k encoders:

- DINOv2-small image features
- contra-bottleneck T5 caption features, averaged across five captions

The panel intentionally uses row-sensitive measures from the paper's
global/local distinction: linear CKA, pairwise distance-matrix correlation
(RSA-style), and mutual-kNN. Row-invariant eigenvalue summaries are excluded
because a row-permutation null cannot assess them.

The artifact class is a reduced reproduction. Whether the reported split
appears is a separate empirical result; it is currently not recovered.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "papers" / "Aristotelian-main"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from calibrated_similarity import calibrate
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, set_lab_style, style_axes
from repconvlab.preprocess import prepare_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="outputs/embeddings/cave_dinov2_small.npy")
    parser.add_argument("--captions", default="outputs/embeddings/cave_t5_captions.npy")
    parser.add_argument("--captions-per-image", type=int, default=5)
    parser.add_argument("--max-points", type=int, default=512)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/aristotelian_crossmodal")
    args = parser.parse_args()

    image_path, caption_path = Path(args.images), Path(args.captions)
    missing = [str(path) for path in (image_path, caption_path) if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing cached features:\n  "
            + "\n  ".join(missing)
            + "\nSee docs/runbook.md for extraction and provenance requirements."
        )
    images = np.load(image_path).astype(np.float64)
    captions = np.load(caption_path).astype(np.float64)
    if captions.shape[0] != images.shape[0] * args.captions_per_image:
        raise SystemExit(
            f"expected {images.shape[0] * args.captions_per_image} captions, "
            f"got {captions.shape[0]}"
        )
    caption_mean = captions.reshape(images.shape[0], args.captions_per_image, -1).mean(axis=1)
    rng = np.random.default_rng(args.seed)
    n = min(args.max_points, images.shape[0])
    idx = np.sort(rng.choice(images.shape[0], size=n, replace=False))
    x = prepare_features(images[idx])
    y = prepare_features(caption_mean[idx])
    k = min(args.k, n - 1)

    x_t = torch.from_numpy(x.astype(np.float32))
    y_t = torch.from_numpy(y.astype(np.float32))
    generator = torch.Generator().manual_seed(args.seed)
    metrics = {
        "linear_cka": _linear_cka,
        "rsa_spearman": _rsa_spearman,
        "mutual_knn": lambda a, b: _mutual_knn(a, b, k=k),
    }
    family = {
        "linear_cka": "global",
        "rsa_spearman": "global",
        "mutual_knn": "local",
    }
    rows = []
    for name, metric in metrics.items():
        raw = float(metric(x_t, y_t))
        gated, p_value, threshold = calibrate(
            x_t,
            y_t,
            metric,
            K=args.permutations,
            alpha=0.05,
            smax=1.0,
            generator=generator,
        )
        rows.append(
            {
                "metric": name,
                "family": family[name],
                "n_points": n,
                "raw": raw,
                "null_threshold_95": float(threshold),
                "gated": float(gated),
                "p_value": float(p_value),
                "permutations": args.permutations,
                "implementation": "vendored calibrated_similarity Algorithm 1",
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "aristotelian_crossmodal.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    fig_path = output_dir / "aristotelian_crossmodal.png"
    _plot(rows, fig_path)
    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    for row in rows:
        print(
            f"{row['metric']:<24} raw {row['raw']:.3f}  "
            f"tau95 {row['null_threshold_95']:.3f}  gated {row['gated']:.3f}  "
            f"p={row['p_value']:.3f}"
        )


def _linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Biased linear CKA, matching the paper's baseline estimator."""

    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross = torch.linalg.norm(x.T @ y) ** 2
    denom = torch.linalg.norm(x.T @ x) * torch.linalg.norm(y.T @ y)
    return cross / denom.clamp_min(1e-12)


def _rankdata(values: torch.Tensor) -> torch.Tensor:
    """Ranks without tie averaging; distances are effectively continuous here."""

    order = torch.argsort(values)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(values.numel(), dtype=torch.float32, device=values.device)
    return ranks


def _rsa_spearman(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Spearman RSA over upper-triangular Euclidean dissimilarities."""

    tri = torch.triu_indices(x.shape[0], x.shape[0], offset=1, device=x.device)
    dx = torch.cdist(x, x)[tri[0], tri[1]]
    dy = torch.cdist(y, y)[tri[0], tri[1]]
    rx = _rankdata(dx)
    ry = _rankdata(dy)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return (rx @ ry) / (torch.linalg.norm(rx) * torch.linalg.norm(ry)).clamp_min(1e-12)


def _mutual_knn(x: torch.Tensor, y: torch.Tensor, *, k: int) -> torch.Tensor:
    """Mean overlap of within-space k-nearest-neighbour sets."""

    x = torch.nn.functional.normalize(x, dim=1)
    y = torch.nn.functional.normalize(y, dim=1)
    sx = x @ x.T
    sy = y @ y.T
    sx.fill_diagonal_(-torch.inf)
    sy.fill_diagonal_(-torch.inf)
    ix = sx.topk(k, dim=1).indices
    iy = sy.topk(k, dim=1).indices
    overlap = (ix[:, :, None] == iy[:, None, :]).any(dim=2).float().sum(dim=1)
    return overlap.mean() / k


def _plot(rows: list[dict[str, float | int | str]], path: Path) -> None:
    set_lab_style()
    names = [str(row["metric"]).replace("_", "\n") for row in rows]
    x = np.arange(len(rows))
    colors = [BLUE, TEAL, ACCENT]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(
        x - 0.2,
        [float(row["raw"]) for row in rows],
        width=0.4,
        color=colors,
        alpha=0.55,
        label="raw",
    )
    ax.bar(
        x + 0.2,
        [float(row["gated"]) for row in rows],
        width=0.4,
        color=colors,
        label="calibrated",
    )
    ax.scatter(
        x,
        [float(row["null_threshold_95"]) for row in rows],
        marker="_",
        s=180,
        color=MUTED,
        label="95% null threshold",
        zorder=4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("similarity")
    ax.set_title("Aristotelian cross-modal reduced reproduction", color=INK)
    ax.legend(fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
