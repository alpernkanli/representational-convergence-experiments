"""Real embedding smoke test.

This intentionally does not download models or datasets. It compares two local
embedding matrices produced elsewhere, including cached paper-repo features.

Run with:
    python3 experiments/real_embedding_smoke.py --x path/to/a.npy --y path/to/b.npy
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repconvlab.io import load_embedding_matrix
from repconvlab.alignment import best_layer_alignment
from repconvlab.calibration import calibrate_metric_suite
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
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", help="first embedding matrix: .npy, .npz, .pt, or .pth")
    parser.add_argument("--y", help="second embedding matrix: .npy, .npz, .pt, or .pth")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--clip-quantile", type=float, default=0.95)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-truncate",
        action="store_true",
        help="explicitly permit mismatched row counts by taking the shared prefix",
    )
    parser.add_argument("--output", default="outputs/real_embedding_smoke.csv")
    args = parser.parse_args()

    if not args.x or not args.y:
        raise SystemExit(
            "No embedding matrices provided.\n"
            "Use: python3 experiments/real_embedding_smoke.py --x A.npy --y B.npy\n"
            "Supported formats: .npy, .npz, .pt, .pth. This script does not download models."
        )

    x = load_embedding_matrix(args.x)
    y = load_embedding_matrix(args.y)
    x, y = _align_samples(x, y, allow_truncate=args.allow_truncate)
    x, y = _cap_points(x, y, max_points=args.max_points)

    if x.ndim == 3 or y.ndim == 3:
        row = _layerwise_row(x, y, args)
    else:
        row = _matrix_row(x, y, args)

    row = {"x": args.x, "y": args.y, **row}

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


def _align_samples(
    x: np.ndarray,
    y: np.ndarray,
    *,
    allow_truncate: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n = min(x.shape[0], y.shape[0])
    if x.shape[0] != y.shape[0]:
        if not allow_truncate:
            raise ValueError(
                f"row mismatch {x.shape[0]} vs {y.shape[0]}; paired evidence requires "
                "an ordering manifest. Pass --allow-truncate only when the shared "
                "prefix is known to be aligned."
            )
        print(f"Row mismatch {x.shape[0]} vs {y.shape[0]}; explicitly using first {n} rows.")
    return x[:n], y[:n]


def _cap_points(
    x: np.ndarray, y: np.ndarray, *, max_points: int
) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    if x.shape[0] <= max_points:
        return x, y
    print(f"Using first {max_points} points for a quick CPU smoke test.")
    return x[:max_points], y[:max_points]


def _matrix_row(x: np.ndarray, y: np.ndarray, args: argparse.Namespace) -> dict[str, object]:
    """Run the metric panel on x and y without silently truncating dims.

    Most metrics (CKA, mutual kNN, distance correlation, the two spectral
    metrics) operate in sample space and do not require matched feature
    dimensions. Only `paired_cosine` requires same dim; when dims differ it is
    skipped (and the dim mismatch is surfaced via separate `x_dim`/`y_dim`
    columns and a printed note). This avoids the silent confound where the
    smaller-dim model's representation gets truncated against the larger.
    """
    x = prepare_features(
        x,
        clip_quantile=args.clip_quantile,
        normalize=not args.no_normalize,
    )
    y = prepare_features(
        y,
        clip_quantile=args.clip_quantile,
        normalize=not args.no_normalize,
    )
    k = min(args.k, x.shape[0] - 1)
    same_dim = x.shape[1] == y.shape[1]
    if not same_dim:
        print(
            f"Dim mismatch {x.shape[1]} vs {y.shape[1]}; running CKA/kNN/distance/spectral "
            "on full matrices. paired_cosine is undefined for unequal dims and is skipped."
        )

    row: dict[str, object] = {
        "mode": "matrix",
        "n_points": x.shape[0],
        "x_dim": x.shape[1],
        "y_dim": y.shape[1],
        "k": k,
        "paired_cosine": float(paired_cosine(x, y)) if same_dim else float("nan"),
        "linear_cka": float(linear_cka(x, y)),
        "mutual_knn": float(mutual_knn(x, y, k=k)),
        "distance_corr": float(distance_correlation(x, y)),
        "cov_eig_corr": float(covariance_eigenvalue_correlation(x, y)),
        "laplacian_align": float(graph_laplacian_alignment(x, y, k=k)),
    }

    if args.calibrate:
        metrics = metric_functions(k=k)
        if not same_dim:
            metrics.pop("paired_cosine", None)
        calibrated = calibrate_metric_suite(
            x,
            y,
            metrics,
            permutations=args.permutations,
            seed=args.seed,
        )
        for name, result in calibrated.items():
            row[f"{name}_calibrated"] = result.calibrated
            row[f"{name}_p_value"] = result.p_value
            row[f"{name}_null_mean"] = result.mean_null

    return row


def _layerwise_row(
    x: np.ndarray, y: np.ndarray, args: argparse.Namespace
) -> dict[str, object]:
    k = min(args.k, x.shape[0] - 1)
    cka = best_layer_alignment(
        x,
        y,
        linear_cka,
        clip_quantile=args.clip_quantile,
        normalize=not args.no_normalize,
    )
    knn = best_layer_alignment(
        x,
        y,
        lambda a, b: mutual_knn(a, b, k=k),
        clip_quantile=args.clip_quantile,
        normalize=not args.no_normalize,
    )
    return {
        "mode": "layerwise",
        "n_points": x.shape[0],
        "x_layers": x.shape[1] if x.ndim == 3 else 1,
        "y_layers": y.shape[1] if y.ndim == 3 else 1,
        "k": k,
        "best_linear_cka": cka.score,
        "best_linear_cka_x_layer": cka.x_layer,
        "best_linear_cka_y_layer": cka.y_layer,
        "best_mutual_knn": knn.score,
        "best_mutual_knn_x_layer": knn.x_layer,
        "best_mutual_knn_y_layer": knn.y_layer,
    }


if __name__ == "__main__":
    main()
