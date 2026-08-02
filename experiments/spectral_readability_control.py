"""Synthetic control: periodic structure can be present but not stably readable.

Two representations contain the same clean period-10 circle inside every
ten-value block:

- ``stable_basis`` uses one coordinate plane for every block.
- ``rotating_basis`` puts each block's circle in a fresh random plane.

Their window-local period-10 power is therefore the same by construction.
A linear probe trained on early blocks generalizes to later blocks only when
the periodic phase is expressed in a stable basis. This is a constructive
companion to Part 2's ``present != readable`` distinction, not a reproduction
of Fu et al.'s model comparison.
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

from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, set_lab_style, style_axes


def make_periodic_spaces(
    *,
    period: int = 10,
    blocks: int = 20,
    dim: int = 32,
    noise: float = 0.01,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return stable-basis, rotating-basis spaces and modulo labels."""

    if period < 3 or blocks < 3 or dim < 2:
        raise ValueError("need period >= 3, blocks >= 3, and dim >= 2")
    rng = np.random.default_rng(seed)
    phase = np.arange(period)
    circle = np.column_stack(
        [
            np.cos(2.0 * np.pi * phase / period),
            np.sin(2.0 * np.pi * phase / period),
        ]
    )
    stable_plane = np.linalg.qr(rng.normal(size=(dim, 2)))[0]
    stable = np.vstack([circle @ stable_plane.T for _ in range(blocks)])
    rotating = []
    for _ in range(blocks):
        plane = np.linalg.qr(rng.normal(size=(dim, 2)))[0]
        rotating.append(circle @ plane.T)
    rotating_array = np.vstack(rotating)
    stable += noise * rng.normal(size=stable.shape)
    rotating_array += noise * rng.normal(size=rotating_array.shape)
    labels = np.tile(np.arange(period), blocks)
    return stable, rotating_array, labels


def local_period_power(x: np.ndarray, *, period: int) -> float:
    """Mean fraction of non-DC power at the fundamental within each block."""

    if x.shape[0] % period:
        raise ValueError("row count must be divisible by period")
    blocks = x.reshape(-1, period, x.shape[1])
    scores = []
    for block in blocks:
        centered = block - block.mean(axis=0, keepdims=True)
        spectrum = np.abs(np.fft.rfft(centered, axis=0)) ** 2
        non_dc = spectrum[1:].sum()
        scores.append(float(spectrum[1].sum() / max(non_dc, 1e-12)))
    return float(np.mean(scores))


def heldout_block_probe_accuracy(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    period: int,
    train_blocks: int,
    ridge: float = 1.0,
) -> float:
    """Multiclass ridge accuracy on entirely unseen periodic blocks."""

    split = train_blocks * period
    x_tr, x_te = x[:split], x[split:]
    y_tr, y_te = labels[:split], labels[split:]
    mean = x_tr.mean(axis=0, keepdims=True)
    x_tr = x_tr - mean
    x_te = x_te - mean
    x_tr = np.column_stack([x_tr, np.ones(x_tr.shape[0])])
    x_te = np.column_stack([x_te, np.ones(x_te.shape[0])])
    targets = np.eye(period)[y_tr]
    reg = ridge * np.eye(x_tr.shape[1])
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ targets)
    return float(np.mean((x_te @ weights).argmax(axis=1) == y_te))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", type=int, default=10)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--train-blocks", type=int, default=15)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/spectral_readability_control")
    args = parser.parse_args()
    if not 1 <= args.train_blocks < args.blocks:
        raise SystemExit("--train-blocks must be between 1 and blocks-1")

    stable, rotating, labels = make_periodic_spaces(
        period=args.period,
        blocks=args.blocks,
        dim=args.dim,
        noise=args.noise,
        seed=args.seed,
    )
    rows = []
    for name, x in (("stable_basis", stable), ("rotating_basis", rotating)):
        rows.append(
            {
                "condition": name,
                "local_period_power": local_period_power(x, period=args.period),
                "heldout_mod_probe_accuracy": heldout_block_probe_accuracy(
                    x,
                    labels,
                    period=args.period,
                    train_blocks=args.train_blocks,
                ),
                "chance": 1.0 / args.period,
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "spectral_readability_control.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    fig_path = output_dir / "spectral_readability_control.png"
    _plot(rows, args.period, fig_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    for row in rows:
        print(
            f"{row['condition']}: local power {row['local_period_power']:.3f}, "
            f"held-out probe {row['heldout_mod_probe_accuracy']:.3f}"
        )


def _plot(rows: list[dict[str, float | str]], period: int, path: Path) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1))
    names = [str(row["condition"]).replace("_", "\n") for row in rows]
    colors = [BLUE, ACCENT]
    axes[0].bar(names, [float(row["local_period_power"]) for row in rows], color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"Period-{period} power is present")
    axes[0].set_ylabel("window-local power fraction")
    style_axes(axes[0])
    axes[1].bar(
        names,
        [float(row["heldout_mod_probe_accuracy"]) for row in rows],
        color=colors,
    )
    axes[1].axhline(1.0 / period, color=MUTED, ls="--", lw=1.0, label="chance")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Stable readout is not")
    axes[1].set_ylabel("held-out mod probe accuracy")
    axes[1].legend(fontsize=8)
    style_axes(axes[1])
    fig.suptitle("The same local periodic carrier can have different accessibility", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
