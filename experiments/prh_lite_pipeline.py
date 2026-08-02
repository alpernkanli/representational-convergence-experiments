"""PRH-lite: pair image features with caption features and report metrics.

This expects two embedding files produced by extract_vision_embeddings.py and
extract_open_model_embeddings.py, paired row-by-row (the i-th image goes with
the i-th caption). It reports the full metric panel including spectral and
behavioral metrics so the disagreement between geometric and relational claims
is visible at a glance.

Run:
    python3 experiments/prh_lite_pipeline.py \\
        --image outputs/embeddings/dinov2_small.npy \\
        --text  outputs/embeddings/qwen35_4b_last.npy

Note: 2-D [n, d] inputs get the full metric panel (and --calibrate);
3-D [n, layers, d] inputs fall back to a best-layer-pair search, where
--calibrate does not apply.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repconvlab.alignment import best_layer_alignment
from repconvlab.behavior import retrieval_rank_agreement, self_retrieval_consistency
from repconvlab.calibration import calibrate_metric_suite
from repconvlab.io import load_embedding_matrix
from repconvlab.metrics import (
    distance_correlation,
    linear_cka,
    metric_functions,
    mutual_knn,
    paired_cosine,
)
from repconvlab.preprocess import prepare_features
from repconvlab.spectral import (
    covariance_eigenvalue_correlation,
    graph_laplacian_alignment,
    spectral_overlap,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="image feature file: .npy/.npz/.pt")
    parser.add_argument("--text", help="text feature file: .npy/.npz/.pt")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="synthesize paired image/text features and run the full pipeline",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rank-k", type=int, default=50)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--clip-quantile", type=float, default=0.95)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-truncate",
        action="store_true",
        help="explicitly permit mismatched row counts by taking the shared prefix",
    )
    parser.add_argument("--output", default="outputs/prh_lite/results.csv")
    args = parser.parse_args()

    if args.dry_run:
        image, text = _synthetic_paired_features(seed=args.seed)
        args.image = args.image or "<dry-run image>"
        args.text = args.text or "<dry-run text>"
        print(
            "Dry run: synthesized 256 paired 'image' and 'text' features sharing a "
            "shared latent factor plus modality-specific noise."
        )
    else:
        if not args.image or not args.text:
            raise SystemExit(
                "Provide --image and --text feature files, or pass --dry-run for "
                "a synthetic smoke pass."
            )
        image = load_embedding_matrix(args.image)
        text = load_embedding_matrix(args.text)

    if image.shape[0] != text.shape[0]:
        n = min(image.shape[0], text.shape[0])
        if not args.allow_truncate:
            raise ValueError(
                f"row mismatch {image.shape[0]} vs {text.shape[0]}; paired evidence "
                "requires a shared ordering manifest. Pass --allow-truncate only "
                "when the prefixes are known to align."
            )
        print(
            f"Row mismatch {image.shape[0]} vs {text.shape[0]}; "
            f"explicitly using first {n}."
        )
        image, text = image[:n], text[:n]

    if image.shape[0] > args.max_points:
        print(f"Capping at {args.max_points} points for the smoke pass.")
        image, text = image[: args.max_points], text[: args.max_points]

    row: dict[str, object] = {"image": args.image, "text": args.text}

    if image.ndim == 3 or text.ndim == 3:
        if args.calibrate:
            print(
                "Note: layerwise mode (3-D input) does not support --calibrate; "
                "reporting uncalibrated best-layer alignment. Pass 2-D matrices "
                "for the calibrated panel."
            )
        row.update(_layerwise(image, text, args))
    else:
        row.update(_matrix(image, text, args))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"Wrote {output}")
    print()
    for key, value in row.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


def _matrix(image: np.ndarray, text: np.ndarray, args) -> dict[str, object]:
    image = prepare_features(image, clip_quantile=args.clip_quantile)
    text = prepare_features(text, clip_quantile=args.clip_quantile)
    k = min(args.k, image.shape[0] - 1)
    out: dict[str, object] = {
        "mode": "matrix",
        "n_points": image.shape[0],
        "image_dim": image.shape[1],
        "text_dim": text.shape[1],
        "k": k,
        "paired_cosine_same_dim": float(paired_cosine(image, text))
        if image.shape[1] == text.shape[1]
        else float("nan"),
        "linear_cka": float(linear_cka(image, text)),
        "distance_corr": float(distance_correlation(image, text)),
        "mutual_knn": float(mutual_knn(image, text, k=k)),
        "self_retrieval": float(self_retrieval_consistency(image, text, k=k)),
        "rank_agreement": float(
            retrieval_rank_agreement(
                image, image, text, text, k=min(args.rank_k, image.shape[0] - 1)
            )
        ),
        "cov_eig_corr": float(covariance_eigenvalue_correlation(image, text)),
        "spectral_overlap_top8": float(spectral_overlap(image, text, k=8)),
        "laplacian_align": float(graph_laplacian_alignment(image, text, k=k)),
    }
    if args.calibrate:
        calibrated = calibrate_metric_suite(
            image,
            text,
            metric_functions(k=k),
            permutations=args.permutations,
            seed=args.seed,
        )
        for name, result in calibrated.items():
            out[f"{name}_calibrated"] = result.calibrated
            out[f"{name}_p_value"] = result.p_value
    return out


def _layerwise(image: np.ndarray, text: np.ndarray, args) -> dict[str, object]:
    k = min(args.k, image.shape[0] - 1)
    cka = best_layer_alignment(
        image, text, linear_cka, clip_quantile=args.clip_quantile
    )
    knn = best_layer_alignment(
        image,
        text,
        lambda a, b: mutual_knn(a, b, k=k),
        clip_quantile=args.clip_quantile,
    )
    return {
        "mode": "layerwise",
        "n_points": image.shape[0],
        "image_layers": image.shape[1] if image.ndim == 3 else 1,
        "text_layers": text.shape[1] if text.ndim == 3 else 1,
        "k": k,
        "best_linear_cka": cka.score,
        "best_linear_cka_image_layer": cka.x_layer,
        "best_linear_cka_text_layer": cka.y_layer,
        "best_mutual_knn": knn.score,
        "best_mutual_knn_image_layer": knn.x_layer,
        "best_mutual_knn_text_layer": knn.y_layer,
    }


def _synthetic_paired_features(
    *, n: int = 256, shared_dim: int = 32, image_dim: int = 384, text_dim: int = 512, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Build paired image/text features that share a latent factor.

    The pair shares a low-dimensional structure but lives in different ambient
    spaces with modality-specific noise. This is the minimal regime where PRH
    has anything to say: convergence should show up on relational/spectral
    metrics, not on coordinate-aligned ones.
    """

    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, shared_dim))
    image_mix = rng.normal(size=(shared_dim, image_dim))
    text_mix = rng.normal(size=(shared_dim, text_dim))
    image = shared @ image_mix + 0.2 * rng.normal(size=(n, image_dim))
    text = shared @ text_mix + 0.2 * rng.normal(size=(n, text_dim))
    return image, text


if __name__ == "__main__":
    main()
