"""µ7 reduced reproduction: cross-family periodic number representations.

Fu et al. (2026) report period-2/5/10 Fourier spikes across many independently
trained language-model families, then distinguish spectral presence from
linear modulo readability. This depth reproduction applies that same
two-tier test to GPT-2, Pythia, Qwen2.5 and two Qwen3.5 scales on the
identical 0..100 prompt sequence.

It is intentionally smaller than the paper's architecture sweep, but unlike a
same-family size comparison it crosses an independent model-family boundary.
The result may recover or fail to recover the paper's pattern; both outcomes
are retained.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, ORANGE, TEAL, VIOLET, set_lab_style, style_axes, style_legend
from spikes_and_circles import _multiclass_probe_accuracy, number_spectrum


MODELS = {
    "qwen3.5-4b": {
        "path": "outputs/embeddings/qwen35_4b_c1_layers.npy",
        "hf_id": "qwen35-4b",
        "color": BLUE,
    },
    "gpt2": {
        "path": "outputs/embeddings/gpt2_c1_layers.npy",
        "hf_id": "openai-community/gpt2",
        "color": ACCENT,
    },
    "pythia-410m": {
        "path": "outputs/embeddings/pythia_410m_c1_layers.npy",
        "hf_id": "pythia-410m",
        "color": TEAL,
    },
    "qwen2.5-1.5b": {
        "path": "outputs/embeddings/qwen25_1_5b_c1_layers.npy",
        "hf_id": "qwen25-1.5b",
        "color": VIOLET,
    },
    "qwen3.5-9b": {
        "path": "outputs/embeddings/qwen35_9b_c1_layers.npy",
        "hf_id": "qwen35-9b",
        "color": ORANGE,
    },
    "smollm2-360m": {
        "path": "outputs/embeddings/smollm2_360m_c1_layers.npy",
        "hf_id": "smollm2-360m",
        "color": MUTED,
    },
}
PERIODS = (2, 5, 10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", default=MODELS["qwen3.5-4b"]["path"])
    parser.add_argument("--gpt2", default=MODELS["gpt2"]["path"])
    parser.add_argument("--pythia", default=MODELS["pythia-410m"]["path"])
    parser.add_argument("--qwen25", default=MODELS["qwen2.5-1.5b"]["path"])
    parser.add_argument("--qwen9", default=MODELS["qwen3.5-9b"]["path"])
    parser.add_argument("--smollm2", default=MODELS["smollm2-360m"]["path"])
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-extract-missing", action="store_true")
    parser.add_argument("--output-dir", default="outputs/convergent_evolution")
    args = parser.parse_args()

    paths = {
        "qwen3.5-4b": Path(args.qwen),
        "gpt2": Path(args.gpt2),
        "pythia-410m": Path(args.pythia),
        "qwen2.5-1.5b": Path(args.qwen25),
        "qwen3.5-9b": Path(args.qwen9),
        "smollm2-360m": Path(args.smollm2),
    }
    if not args.no_extract_missing:
        for name, path in paths.items():
            if not path.exists():
                _extract(name, path)
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise SystemExit("missing layer caches:\n  " + "\n  ".join(missing))

    arrays = {name: np.load(path) for name, path in paths.items()}
    for name, array in arrays.items():
        if array.ndim != 3 or array.shape[0] < 101:
            raise SystemExit(f"{name}: expected [>=101, layers, dim], got {array.shape}")

    rows = []
    layer_spectra: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    rng = np.random.default_rng(args.seed)
    for name, array in arrays.items():
        number_layers = array[:101].astype(np.float64)
        spectra = [number_spectrum(number_layers[:, layer, :]) for layer in range(array.shape[1])]
        layer_spectra[name] = spectra
        for period in PERIODS:
            power_by_layer = np.array(
                [_period_power(periods, power, period) for periods, power in spectra]
            )
            best_layer = int(np.argmax(power_by_layer))
            input_power = float(power_by_layer[0])
            null = np.empty(args.permutations)
            for i in range(args.permutations):
                permuted = number_layers[rng.permutation(101), 0, :]
                periods, power = number_spectrum(permuted)
                null[i] = _period_power(periods, power, period)
            z = (input_power - float(null.mean())) / max(float(null.std()), 1e-12)
            labels = np.arange(101) % period
            rows.append(
                {
                    "model": name,
                    "family": str(MODELS[name]["hf_id"]).split("/")[0],
                    "period": period,
                    "input_layer_power": input_power,
                    "input_layer_null_mean": float(null.mean()),
                    "input_layer_z": z,
                    "input_layer_probe_accuracy": _multiclass_probe_accuracy(
                        number_layers[:, 0, :], labels
                    ),
                    "best_layer": best_layer,
                    "best_layer_power": float(power_by_layer[best_layer]),
                    "best_layer_probe_accuracy": _multiclass_probe_accuracy(
                        number_layers[:, best_layer, :], labels
                    ),
                    "chance": 1.0 / period,
                }
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "convergent_evolution.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    fig_path = output_dir / "convergent_evolution.png"
    _plot(rows, layer_spectra, fig_path)
    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    for row in rows:
        print(
            f"{row['model']:<12} P={row['period']:<2} "
            f"input z={row['input_layer_z']:+.2f}, "
            f"probe={row['input_layer_probe_accuracy']:.3f}; "
            f"best L{row['best_layer']} probe={row['best_layer_probe_accuracy']:.3f}"
        )


def _extract(name: str, output: Path) -> None:
    spec = MODELS[name]
    print(f"{name}: extracting missing shared-prompt layer cache -> {output}")
    command = [
        sys.executable,
        str(ROOT / "experiments" / "extract_open_model_embeddings.py"),
        "--model",
        str(spec["hf_id"]),
        "--prompts",
        str(ROOT / "data" / "prompts" / "c1_all.txt"),
        "--output",
        str(output),
        "--save-layers",
        "--pool",
        "last",
        "--dtype",
        "auto",
        "--model-type",
        "causal",
        "--batch-size",
        "8",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def _period_power(periods: np.ndarray, power: np.ndarray, target: int) -> float:
    index = int(np.argmin(np.abs(periods - target)))
    return float(power[index])


def _plot(
    rows: list[dict[str, float | int | str]],
    spectra: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    path: Path,
) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for name, model_spectra in spectra.items():
        periods, power = model_spectra[0]
        axes[0].plot(
            periods,
            power,
            "o-",
            ms=3,
            lw=1.2,
            color=MODELS[name]["color"],
            label=name,
        )
    for period in PERIODS:
        axes[0].axvline(period, color=MUTED, ls="--", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("period over integer sequence 0..100")
    axes[0].set_ylabel("normalized FFT power")
    axes[0].set_title("Input-layer spectral convergence")
    legend = axes[0].legend(fontsize=8)
    style_axes(axes[0])
    style_legend(legend)

    x = np.arange(len(PERIODS))
    width = 0.15
    offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * width
    for offset, name in zip(offsets, MODELS):
        subset = [row for row in rows if row["model"] == name]
        axes[1].bar(
            x + offset,
            [float(row["best_layer_probe_accuracy"]) for row in subset],
            width,
            color=MODELS[name]["color"],
            label=name,
        )
    axes[1].plot(x, [1.0 / period for period in PERIODS], "k_", ms=22, label="chance")
    axes[1].set_xticks(x, [f"mod {period}" for period in PERIODS])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("held-out higher-integer probe accuracy")
    axes[1].set_title("Best-layer geometric readability")
    legend = axes[1].legend(fontsize=8)
    style_axes(axes[1])
    style_legend(legend)
    fig.suptitle(
        "Convergent Evolution depth sweep: six checkpoints, four architectures",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
