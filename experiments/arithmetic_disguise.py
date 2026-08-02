"""µ5 reduced reproduction: is the shown geometry the same as the used algorithm?

Feucht et al. (2026), "Arithmetic in the Wild: Llama Uses Base-10 Addition to
Reason About Cyclic Concepts" (arXiv:2605.01148), report a dissociation: for
month and weekday arithmetic, the model *displays* the semantically correct
cycle (period 12 for months, 7 for weekdays) near the input and output, but
the middle of the computation carries base-10 structure (periods 2, 5, 10)
— a generic decimal adder wearing a calendar costume.

This tests that dissociation layer by layer. Prompts sweep a single integer
offset ("N months after January is", N = 0..35), so any periodic structure in
the hidden states as a function of N is directly measurable. At each layer we
fit two competing circular bases and compare:

- **semantic basis** — cos/sin at the concept's true period (12 or 7).
- **base-10 basis** — cos/sin at periods 2, 5, 10.

Both are matched for parameter count so the comparison is fair, and both are
scored against a shuffled-offset null. The paper's claim predicts the
semantic basis winning at the ends and base-10 competitive or winning in the
middle.

Scope: the paper studies Llama-3.1-8B specifically and backs the claim with
activation patching. This runs on whatever `--model` cache you point it at
(default Qwen3.5-4B) and measures geometry only, so it is an **in-spirit**
reproduction on a different family — the interesting question being whether
the disguise generalizes beyond Llama at all.

INPUT-ENCODING CONTROL, read before quoting any number from this script: the prompt
contains the offset N as digit tokens ("13 months after January is"), so
base-10 periodicity in early layers is at least partly the *input encoding*
of N, not a base-10 adder doing calendar arithmetic. The matched
``integer_mention_control.txt`` cache contains the same integers in a
non-arithmetic sentence. The decisive quantity is therefore task base-10 R²
minus control base-10 R², not task R² alone. This remains a geometric,
cross-task diagnostic rather than the paper's causal activation-patching test.

Extraction (see docs/runbook.md):
    python3 experiments/extract_open_model_embeddings.py --model qwen35-4b \\
      --prompts data/prompts/month_arithmetic.txt \\
      --output outputs/embeddings/qwen35_4b_month_arith_layers.npy \\
      --save-layers --pool last --dtype auto

    python3 experiments/extract_open_model_embeddings.py --model qwen35-4b \\
      --prompts data/prompts/integer_mention_control.txt \\
      --output outputs/embeddings/qwen35_4b_integer_control_layers.npy \\
      --save-layers --pool last --dtype auto

Run:
    python3 experiments/arithmetic_disguise.py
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

from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, set_lab_style, style_axes, style_legend

BASE10_PERIODS = (2.0, 5.0, 10.0)

TASKS = {
    "months": {
        "path": "outputs/embeddings/qwen35_4b_month_arith_layers.npy",
        "semantic_period": 12.0,
    },
    "weekdays": {
        "path": "outputs/embeddings/qwen35_4b_weekday_arith_layers.npy",
        "semantic_period": 7.0,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", default=TASKS["months"]["path"])
    parser.add_argument("--weekdays", default=TASKS["weekdays"]["path"])
    parser.add_argument(
        "--integer-control",
        default="outputs/embeddings/qwen35_4b_integer_control_layers.npy",
    )
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/arithmetic_disguise")
    args = parser.parse_args()

    tasks = {
        "months": (Path(args.months), 12.0),
        "weekdays": (Path(args.weekdays), 7.0),
    }
    control_path = Path(args.integer_control)
    missing = [str(p) for p, _ in tasks.values() if not p.exists()]
    if not control_path.exists():
        missing.append(str(control_path))
    if missing:
        raise SystemExit(
            "Missing cached embeddings:\n  " + "\n  ".join(missing) + "\n"
            "Extract the arithmetic and matched integer-control prompt sets first "
            "(see the docstring)."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    control_tensor = np.load(control_path)
    for task, (path, semantic_period) in tasks.items():
        tensor = np.load(path)
        if tensor.shape != control_tensor.shape:
            raise SystemExit(
                f"{task} tensor {tensor.shape} does not match integer control "
                f"{control_tensor.shape}"
            )
        offsets = np.arange(tensor.shape[0], dtype=np.float64)
        semantic = _circular_basis(offsets, [semantic_period])
        # Match parameter count: base-10 uses three periods, so give the
        # semantic basis its harmonics too rather than comparing 2 dims to 6.
        semantic_matched = _circular_basis(
            offsets, [semantic_period, semantic_period / 2.0, semantic_period / 3.0]
        )
        base10 = _circular_basis(offsets, BASE10_PERIODS)

        for layer in range(tensor.shape[1]):
            y = tensor[:, layer, :].astype(np.float64)
            y = y - y.mean(axis=0, keepdims=True)
            control_y = control_tensor[:, layer, :].astype(np.float64)
            control_y = control_y - control_y.mean(axis=0, keepdims=True)
            task_base10 = _fit_r2(base10, y)
            control_base10 = _fit_r2(base10, control_y)
            rows.append(
                {
                    "task": task,
                    "layer": layer,
                    "semantic_period": semantic_period,
                    "r2_semantic": _fit_r2(semantic, y),
                    "r2_semantic_matched": _fit_r2(semantic_matched, y),
                    "r2_base10": task_base10,
                    "r2_base10_integer_control": control_base10,
                    "r2_base10_excess_over_control": task_base10 - control_base10,
                    "null_mean": _null(base10, y, permutations=args.permutations, seed=args.seed),
                }
            )

    csv_path = output_dir / "arithmetic_disguise.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = output_dir / "arithmetic_disguise.png"
    _plot(rows, fig_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    print()
    _print_summary(rows)


def _circular_basis(values: np.ndarray, periods) -> np.ndarray:
    cols = []
    for period in periods:
        angle = 2.0 * np.pi * values / period
        cols.append(np.cos(angle))
        cols.append(np.sin(angle))
    basis = np.stack(cols, axis=1)
    return basis - basis.mean(axis=0, keepdims=True)


def _fit_r2(basis: np.ndarray, y: np.ndarray) -> float:
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    residual = y - basis @ coef
    total = float((y**2).sum())
    if total <= 0:
        return 0.0
    return float(1.0 - (residual**2).sum() / total)


def _null(basis: np.ndarray, y: np.ndarray, *, permutations: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    scores = [_fit_r2(basis, y[rng.permutation(y.shape[0])]) for _ in range(permutations)]
    return float(np.mean(scores))


def _plot(rows: list[dict[str, object]], path: Path) -> None:
    set_lab_style()
    tasks = sorted({str(r["task"]) for r in rows})
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 4.6), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, task in zip(axes, tasks):
        sub = [r for r in rows if r["task"] == task]
        layers = np.array([r["layer"] for r in sub])
        semantic = np.array([r["r2_semantic_matched"] for r in sub])
        base10 = np.array([r["r2_base10"] for r in sub])
        control = np.array([r["r2_base10_integer_control"] for r in sub])
        null = np.array([r["null_mean"] for r in sub])
        period = sub[0]["semantic_period"]

        ax.plot(layers, semantic, "o-", ms=3.5, color=TEAL, lw=1.6, label=f"semantic (P={period:g} + harmonics)")
        ax.plot(layers, base10, "s-", ms=3.5, color=ACCENT, lw=1.6, label="base-10 (P=2,5,10)")
        ax.plot(
            layers,
            control,
            "^-",
            ms=3.0,
            color=BLUE,
            lw=1.2,
            label="same integers, no arithmetic",
        )
        ax.plot(layers, null, color=MUTED, lw=1.0, ls="--", label="shuffled-offset null")
        ax.fill_between(
            layers, semantic, base10,
            where=base10 >= semantic, color=ACCENT, alpha=0.12, lw=0,
            label="base-10 ahead",
        )
        ax.set_xlabel("layer")
        ax.set_title(task, fontsize=11)
        style_axes(ax)

    axes[0].set_ylabel("variance explained (R²)")
    legend = axes[-1].legend(fontsize=8, loc="best")
    style_legend(legend)
    fig.suptitle(
        "Shown geometry vs used algorithm: which periodicity explains each layer?",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _print_summary(rows: list[dict[str, object]]) -> None:
    for task in sorted({str(r["task"]) for r in rows}):
        sub = [r for r in rows if r["task"] == task]
        semantic = np.array([float(r["r2_semantic_matched"]) for r in sub])
        base10 = np.array([float(r["r2_base10"]) for r in sub])
        control = np.array([float(r["r2_base10_integer_control"]) for r in sub])
        null = np.array([float(r["null_mean"]) for r in sub])
        period = sub[0]["semantic_period"]
        ahead = base10 > semantic
        print(f"{task} (semantic period {period:g}):")
        print(f"    layers where base-10 explains more: {int(ahead.sum())}/{len(sub)}")
        if ahead.any():
            spans = np.flatnonzero(ahead)
            print(f"    those layers: {spans.min()}-{spans.max()} (e.g. {list(spans[:8])})")
        print(f"    mean R²  semantic {semantic.mean():.3f}   base-10 {base10.mean():.3f}   null {null.mean():.3f}")
        print(
            f"    matched integer control {control.mean():.3f}   "
            f"task excess {np.mean(base10 - control):+.3f}"
        )
        first, last = sub[0], sub[-1]
        print(
            f"    first layer: semantic {float(first['r2_semantic_matched']):.3f} vs base-10 {float(first['r2_base10']):.3f}"
        )
        print(
            f"    last  layer: semantic {float(last['r2_semantic_matched']):.3f} vs base-10 {float(last['r2_base10']):.3f}"
        )
        print()


if __name__ == "__main__":
    main()
