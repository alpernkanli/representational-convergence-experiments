"""Cycle 1 first contact: number spectra (µ7) and calendar circles (µ3).

Two published phenomena, reproduced at laptop scale on cached Qwen hidden
states:

- Convergent Evolution (Fu et al., 2026): number embeddings carry Fourier
  structure with power spikes at characteristic periods (2, 5, 10). Here:
  Detrended, windowed FFT along the value axis of the 0..100 token
  embeddings, both Qwen3.5 sizes overlaid, plus held-out mod-2/5/10 probes.
- Not All Features Are One-Dimensionally Linear (Engels et al., 2024):
  weekday/month tokens form circles. Here: 2-D PCA of the 7 weekday and 12
  month token states, English and Turkish, with a quantitative calendar-order
  adjacency score against permutation nulls and a full layer sweep.

Honest scope: this is token-level first contact, not the papers' full
method. Qwen's tokenizer splits multi-digit numbers into digit tokens and
``--pool last`` keeps the state after the final digit; the circle plots use
bare-token prompts, not in-context activations or SAE features. Label any
claim from this script accordingly (partial / in-spirit).

Inputs are produced by (see docs/runbook.md):

    python3 experiments/extract_open_model_embeddings.py \\
      --model qwen35-4b --prompts data/prompts/c1_all.txt \\
      --output outputs/embeddings/qwen35_4b_c1_layers.npy \\
      --save-layers --pool last --dtype auto

Run:
    python3 experiments/spikes_and_circles.py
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
    VIOLET,
    set_lab_style,
    style_axes,
    style_legend,
)

# Row layout of data/prompts/c1_all.txt (numbers, then EN weekdays, EN months,
# TR weekdays, TR months). Keep in sync with that file.
NUMBERS = slice(0, 101)
SEGMENTS = {
    "weekdays_en": (slice(101, 108), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
    "months_en": (
        slice(108, 120),
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    ),
    "weekdays_tr": (slice(120, 127), ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]),
    "months_tr": (
        slice(127, 139),
        ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"],
    ),
}
MARK_PERIODS = (2.0, 5.0, 10.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-4b", default="outputs/embeddings/qwen35_4b_c1_layers.npy")
    parser.add_argument("--emb-9b", default="outputs/embeddings/qwen35_9b_c1_layers.npy")
    parser.add_argument("--layer", type=int, default=-1, help="hidden layer index (default: last)")
    parser.add_argument("--circle-model", choices=["4b", "9b"], default="4b")
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--output-dir", default="outputs/spikes_and_circles")
    args = parser.parse_args()

    paths = {"4b": Path(args.emb_4b), "9b": Path(args.emb_9b)}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing cached embeddings:\n  " + "\n  ".join(missing) + "\n"
            "Generate them with extract_open_model_embeddings.py on "
            "data/prompts/c1_all.txt (see the docstring)."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    layers = {name: np.load(p) for name, p in paths.items()}
    for name, arr in layers.items():
        if arr.ndim != 3 or arr.shape[0] != 139:
            raise SystemExit(f"{name}: expected [139, layers, dim], got {arr.shape}")

    chosen = {name: arr[:, args.layer, :].astype(np.float64) for name, arr in layers.items()}

    spectra = {name: number_spectrum(x[NUMBERS]) for name, x in chosen.items()}
    _write_spectrum_csv(spectra, output_dir / "number_spectrum.csv")
    _plot_spectrum(spectra, args.layer, output_dir / "number_spectrum.png")
    readability = _period_readability(chosen)
    _write_dict_rows(readability, output_dir / "period_readability.csv")

    circle_x = chosen[args.circle_model]
    circle_rows = _circle_layer_sweep(
        layers,
        permutations=args.permutations,
        seed=0,
    )
    _write_dict_rows(circle_rows, output_dir / "circle_layerwise.csv")
    _plot_circles(
        circle_x,
        args.circle_model,
        args.layer % layers[args.circle_model].shape[1],
        circle_rows,
        output_dir / "circles.png",
    )

    print(f"Wrote {output_dir / 'number_spectrum.csv'}")
    print(f"Wrote {output_dir / 'number_spectrum.png'}")
    print(f"Wrote {output_dir / 'period_readability.csv'}")
    print(f"Wrote {output_dir / 'circle_layerwise.csv'}")
    print(f"Wrote {output_dir / 'circles.png'}")
    print()
    for name, (periods, power) in spectra.items():
        top = np.argsort(power)[::-1][:5]
        tops = ", ".join(f"P={periods[i]:.2f} ({power[i]:.3f})" for i in top)
        print(f"top periods {name}: {tops}")


def number_spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean normalized FFT power over embedding dims, along the value axis.

    Returns (periods, power) for frequency bins k = 1..N//2 (k = 0 dropped).
    Power is normalized to sum to 1 per model so shapes are comparable
    across models with different dimensionality.
    """
    n = x.shape[0]
    values = np.arange(n, dtype=np.float64)
    design = np.column_stack([np.ones(n), values])
    trend = design @ np.linalg.lstsq(design, x, rcond=None)[0]
    detrended = x - trend
    windowed = detrended * np.hanning(n)[:, None]
    spec = np.abs(np.fft.rfft(windowed, axis=0)) ** 2
    power = spec[1:].mean(axis=1)
    power = power / power.sum()
    ks = np.arange(1, spec.shape[0])
    periods = n / ks
    return periods, power


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, float]:
    centered = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    explained = float((s[:2] ** 2).sum() / (s**2).sum())
    return coords, explained


def _multiclass_probe_accuracy(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    train_end: int = 70,
    ridge: float = 10.0,
) -> float:
    """Ridge probe trained on lower integers and tested on unseen higher ones."""

    if not 1 < train_end < x.shape[0]:
        raise ValueError("train_end must leave non-empty train and test sets")
    classes = int(labels.max()) + 1
    x_tr, x_te = x[:train_end], x[train_end:]
    y_tr, y_te = labels[:train_end], labels[train_end:]
    mean = x_tr.mean(axis=0, keepdims=True)
    scale = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-8)
    x_tr = (x_tr - mean) / scale
    x_te = (x_te - mean) / scale
    x_tr = np.column_stack([x_tr, np.ones(x_tr.shape[0])])
    x_te = np.column_stack([x_te, np.ones(x_te.shape[0])])
    targets = np.eye(classes)[y_tr]
    # Dual ridge solve keeps this cheap when d_model >> number of examples.
    dual = np.linalg.solve(x_tr @ x_tr.T + ridge * np.eye(x_tr.shape[0]), targets)
    weights = x_tr.T @ dual
    pred = (x_te @ weights).argmax(axis=1)
    return float(np.mean(pred == y_te))


def _period_readability(chosen: dict[str, np.ndarray]) -> list[dict[str, float | str]]:
    rows = []
    values = np.arange(101)
    for model, x in chosen.items():
        number_x = x[NUMBERS]
        periods, power = number_spectrum(number_x)
        for period in (2, 5, 10):
            idx = int(np.argmin(np.abs(periods - period)))
            rows.append(
                {
                    "model": model,
                    "period": period,
                    "nearest_fft_period": float(periods[idx]),
                    "normalized_power": float(power[idx]),
                    "heldout_mod_probe_accuracy": _multiclass_probe_accuracy(
                        number_x,
                        values % period,
                    ),
                    "chance": 1.0 / period,
                }
            )
    return rows


def _calendar_order_score(
    coords: np.ndarray,
    *,
    permutations: int,
    seed: int,
) -> tuple[float, float, float]:
    """Calendar-adjacent distance ratio and its permutation-null z-score."""

    n = coords.shape[0]
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    adjacent = float(np.mean([distances[i, (i + 1) % n] for i in range(n)]))
    tri = distances[np.triu_indices(n, k=1)]
    ratio = adjacent / max(float(tri.mean()), 1e-12)
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for i in range(permutations):
        order = rng.permutation(n)
        null_adj = np.mean(
            [distances[order[j], order[(j + 1) % n]] for j in range(n)]
        )
        null[i] = null_adj / max(float(tri.mean()), 1e-12)
    z = (float(null.mean()) - ratio) / max(float(null.std()), 1e-12)
    return ratio, float(null.mean()), z


def _circle_layer_sweep(
    layers: dict[str, np.ndarray],
    *,
    permutations: int,
    seed: int,
) -> list[dict[str, float | int | str]]:
    rows = []
    for model, array in layers.items():
        for layer in range(array.shape[1]):
            for offset, (name, (segment, _)) in enumerate(SEGMENTS.items()):
                coords, explained = pca_2d(array[segment, layer, :].astype(np.float64))
                ratio, null_mean, z = _calendar_order_score(
                    coords,
                    permutations=permutations,
                    seed=seed + layer * len(SEGMENTS) + offset,
                )
                radius = np.linalg.norm(coords - coords.mean(axis=0), axis=1)
                radial_cv = float(radius.std() / max(radius.mean(), 1e-12))
                rows.append(
                    {
                        "model": model,
                        "layer": layer,
                        "segment": name,
                        "pca2_explained": explained,
                        "calendar_adjacency_ratio": ratio,
                        "permutation_null_ratio": null_mean,
                        "calendar_order_z": z,
                        "radial_cv": radial_cv,
                    }
                )
    return rows


def _plot_spectrum(
    spectra: dict[str, tuple[np.ndarray, np.ndarray]],
    layer: int,
    path: Path,
) -> None:
    set_lab_style()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = {"4b": BLUE, "9b": ORANGE}
    for name, (periods, power) in spectra.items():
        ax.plot(periods, power, "o-", ms=3, lw=1.0, color=colors[name], label=f"Qwen3.5-{name.upper()}")
    for p in MARK_PERIODS:
        ax.axvline(p, color=MUTED, lw=0.8, ls="--", zorder=0)
        ax.text(p, ax.get_ylim()[1] * 0.97, f"P={p:g}", color=MUTED, fontsize=8, ha="center", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("period (tokens 0..100, value axis)")
    ax.set_ylabel("normalized FFT power")
    ax.set_title(f"Number-embedding spectra, layer {layer} — do the spikes land at 2/5/10?")
    legend = ax.legend(fontsize=9)
    style_axes(ax)
    style_legend(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_circles(
    x: np.ndarray,
    model: str,
    layer: int,
    circle_rows: list[dict[str, float | int | str]],
    path: Path,
) -> None:
    set_lab_style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    palette = {"weekdays_en": TEAL, "months_en": BLUE, "weekdays_tr": ACCENT, "months_tr": VIOLET}
    for ax, (name, (seg, labels)) in zip(axes.flat, SEGMENTS.items()):
        coords, explained = pca_2d(x[seg])
        ax.scatter(coords[:, 0], coords[:, 1], s=42, color=palette[name], zorder=3)
        for (px, py), lab in zip(coords, labels):
            ax.annotate(lab, (px, py), textcoords="offset points", xytext=(6, 5), fontsize=8, color=INK)
        matching = [
            r
            for r in circle_rows
            if r["model"] == model
            and r["segment"] == name
            and int(r["layer"]) == int(layer)
        ]
        z_text = f", order z={float(matching[0]['calendar_order_z']):.1f}" if matching else ""
        ax.set_title(f"{name}  (PC1+2 {explained:.0%}{z_text})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        style_axes(ax)
    fig.suptitle(
        f"Calendar-token geometry, Qwen3.5-{model.upper()}, layer {layer} — labels show order; no connecting line",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_spectrum_csv(
    spectra: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
) -> None:
    periods = spectra["4b"][0]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "period", "power_4b", "power_9b"])
        for i, p in enumerate(periods):
            writer.writerow([i + 1, f"{p:.4f}", f"{spectra['4b'][1][i]:.6f}", f"{spectra['9b'][1][i]:.6f}"])


def _write_dict_rows(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
