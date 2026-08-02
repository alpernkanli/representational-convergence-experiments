"""µ4 reduced reproduction: are number embeddings on a generalized helix?

Kantamneni & Tegmark (2025), "Language Models Use Trigonometry to Do
Addition" (arXiv:2502.00873), claim that mid-sized LLMs represent numbers on
a *generalized helix*: a linear magnitude axis plus circular components at a
few characteristic periods (they report T = 2, 5, 10, 100).

This reproduces the **geometry half** of that claim on cached Qwen3.5 hidden
states. It does not reproduce the Clock algorithm (activation patching on
addition prompts) — that is the causal half and needs a different harness.
The geometric fit is a reduced reproduction; the causal half remains outside
its scope.

Method: least-squares fit of centered hidden states against a helix design
matrix, layer by layer, scored by fraction of variance explained. Three
controls make the number interpretable:

- **PCA-k ceiling** — the best any rank-k linear model can do. Helix R² can
  never beat it; the informative quantity is how much of that ceiling the
  helix captures (`helix_share`).
- **linear-only** — magnitude axis alone, no circles. The gap between this
  and the helix is what the circular components buy.
- **shuffled-value null** — refit after permuting which embedding belongs to
  which number. Kills the "9 basis functions fit 101 points in high
  dimensions" free lunch. Reported as mean + 3σ band.

Inputs come from `data/prompts/c1_all.txt` (rows 0..100 are the integers);
see the extraction command in `docs/runbook.md`.

Run:
    python3 experiments/helix_fit.py
    python3 experiments/helix_fit.py --periods 2 5 10 100 --permutations 200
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
    ORANGE,
    TEAL,
    set_lab_style,
    style_axes,
    style_legend,
)

NUMBERS = slice(0, 101)
PAPER_PERIODS = (2.0, 5.0, 10.0, 100.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-4b", default="outputs/embeddings/qwen35_4b_c1_layers.npy")
    parser.add_argument("--emb-9b", default="outputs/embeddings/qwen35_9b_c1_layers.npy")
    parser.add_argument(
        "--periods",
        type=float,
        nargs="*",
        default=list(PAPER_PERIODS),
        help="circular periods for the helix basis (paper: 2 5 10 100)",
    )
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/helix_fit")
    args = parser.parse_args()

    paths = {"4b": Path(args.emb_4b), "9b": Path(args.emb_9b)}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing cached embeddings:\n  " + "\n  ".join(missing) + "\n"
            "Extract the C1 token set first (see docs/runbook.md)."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    values = np.arange(101, dtype=np.float64)
    helix = helix_basis(values, args.periods)
    linear = helix_basis(values, [])
    k = helix.shape[1]

    rows: list[dict[str, object]] = []
    for name, path in paths.items():
        tensor = np.load(path)
        if tensor.ndim != 3:
            raise SystemExit(f"{name}: expected [tokens, layers, dim], got {tensor.shape}")
        n_layers = tensor.shape[1]
        for layer in range(n_layers):
            y = tensor[NUMBERS, layer, :].astype(np.float64)
            y = y - y.mean(axis=0, keepdims=True)

            r2_helix = fit_r2(helix, y)
            r2_linear = fit_r2(linear, y)
            r2_pca = pca_ceiling(y, k)
            null_mean, null_std = shuffled_null(
                helix, y, permutations=args.permutations, seed=args.seed
            )
            rows.append(
                {
                    "model": name,
                    "layer": layer,
                    "k": k,
                    "r2_helix": r2_helix,
                    "r2_linear": r2_linear,
                    "r2_pca_ceiling": r2_pca,
                    "helix_share": r2_helix / r2_pca if r2_pca > 0 else float("nan"),
                    "null_mean": null_mean,
                    "null_std": null_std,
                    "z_vs_null": (r2_helix - null_mean) / null_std if null_std > 0 else float("nan"),
                }
            )

    csv_path = output_dir / "helix_fit.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = output_dir / "helix_fit.png"
    _plot(rows, args.periods, fig_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    print()
    _print_summary(rows, args.periods)


def helix_basis(values: np.ndarray, periods) -> np.ndarray:
    """Design matrix: linear magnitude axis + cos/sin pair per period."""
    cols = [values / values.max()]
    for period in periods:
        angle = 2.0 * np.pi * values / period
        cols.append(np.cos(angle))
        cols.append(np.sin(angle))
    basis = np.stack(cols, axis=1)
    return basis - basis.mean(axis=0, keepdims=True)


def fit_r2(basis: np.ndarray, y: np.ndarray) -> float:
    """Fraction of total variance in y explained by a least-squares fit."""
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    residual = y - basis @ coef
    total = float((y**2).sum())
    if total <= 0:
        return 0.0
    return float(1.0 - (residual**2).sum() / total)


def pca_ceiling(y: np.ndarray, k: int) -> float:
    """Best possible variance explained by any rank-k linear model."""
    singular = np.linalg.svd(y, compute_uv=False)
    total = float((singular**2).sum())
    if total <= 0:
        return 0.0
    return float((singular[:k] ** 2).sum() / total)


def shuffled_null(
    basis: np.ndarray, y: np.ndarray, *, permutations: int, seed: int
) -> tuple[float, float]:
    """R² when the value→embedding correspondence is destroyed."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(permutations):
        perm = rng.permutation(y.shape[0])
        scores.append(fit_r2(basis, y[perm]))
    return float(np.mean(scores)), float(np.std(scores))


def _plot(rows: list[dict[str, object]], periods, path: Path) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    styles = {"4b": (BLUE, "Qwen3.5-4B"), "9b": (ORANGE, "Qwen3.5-9B")}

    for ax, model in zip(axes, ["4b", "9b"]):
        sub = [r for r in rows if r["model"] == model]
        layers = np.array([r["layer"] for r in sub])
        helix = np.array([r["r2_helix"] for r in sub])
        linear = np.array([r["r2_linear"] for r in sub])
        ceiling = np.array([r["r2_pca_ceiling"] for r in sub])
        null_mean = np.array([r["null_mean"] for r in sub])
        null_std = np.array([r["null_std"] for r in sub])
        color, label = styles[model]

        ax.fill_between(
            layers,
            null_mean - 3 * null_std,
            null_mean + 3 * null_std,
            color=MUTED,
            alpha=0.25,
            lw=0,
            label="shuffled null ±3σ",
        )
        ax.plot(layers, ceiling, color=MUTED, lw=1.2, ls="--", label=f"PCA-{sub[0]['k']} ceiling")
        ax.plot(layers, helix, "o-", ms=3.5, color=color, lw=1.6, label="helix fit")
        ax.plot(layers, linear, "-", color=TEAL, lw=1.2, alpha=0.85, label="linear only")
        ax.set_xlabel("layer")
        ax.set_title(label, fontsize=11)
        ax.set_ylim(-0.02, 1.02)
        style_axes(ax)

    axes[0].set_ylabel("variance explained (R²)")
    legend = axes[1].legend(fontsize=8, loc="lower right")
    style_legend(legend)
    period_text = ", ".join(f"{p:g}" for p in periods)
    fig.suptitle(
        f"Are number embeddings on a helix? Periods [{period_text}] vs controls",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _print_summary(rows: list[dict[str, object]], periods) -> None:
    period_text = ", ".join(f"{p:g}" for p in periods)
    print(f"Helix basis periods: [{period_text}]  (k = {rows[0]['k']} basis functions)")
    print()
    for model in ["4b", "9b"]:
        sub = [r for r in rows if r["model"] == model]
        best = max(sub, key=lambda r: float(r["helix_share"]))
        print(f"  Qwen3.5-{model.upper()}")
        print(
            f"    best helix_share  layer {best['layer']:>2}: "
            f"R²={float(best['r2_helix']):.3f} of PCA ceiling "
            f"{float(best['r2_pca_ceiling']):.3f} "
            f"({float(best['helix_share']):.1%}), z vs null "
            f"{float(best['z_vs_null']):.1f}"
        )
        last = sub[-1]
        print(
            f"    last layer       {last['layer']:>2}: "
            f"R²={float(last['r2_helix']):.3f}, linear-only "
            f"{float(last['r2_linear']):.3f}, "
            f"share {float(last['helix_share']):.1%}"
        )
        print()


if __name__ == "__main__":
    main()
