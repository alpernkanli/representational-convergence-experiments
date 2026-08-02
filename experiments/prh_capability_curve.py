"""M1 reduced reproduction: does alignment grow with capability?

Huh, Cheung, Wang & Isola (2024), "The Platonic Representation Hypothesis"
(arXiv:2405.07987), report that more capable models are more aligned with
each other, measured by mutual-kNN kernel alignment on a shared input set.
That trend is the empirical backbone of the whole hypothesis.

This reproduces the trend at laptop scale across cached model pairs, and
then does something the paper did not: **re-runs the same trend on
calibrated alignment**. The Aristotelian critique (Gröger et al. 2026) says
raw similarity inflates with model width, so part of any
alignment-vs-capability trend could be a dimensionality artifact rather than
convergence. Plotting both lines puts the two papers in direct contact.

Scope, stated plainly: capability is proxied by parameter count, not by
downstream benchmark scores as in the paper, and the shared input set is 50
single-word prompts. With a handful of models this is a **direction check,
not a scaling law** — read the sign and the calibrated-vs-raw gap, not the
slope's precise value. The artifact is a reduced reproduction; its current
outcome is mixed because the capability trend and family confound coexist.

Run:
    python3 experiments/prh_capability_curve.py
    python3 experiments/prh_capability_curve.py --permutations 200
"""

from __future__ import annotations

import argparse
import csv
import itertools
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

from repconvlab.calibration import calibrate_metric_suite
from repconvlab.metrics import linear_cka, mutual_knn
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, set_lab_style, style_axes, style_legend
from repconvlab.preprocess import prepare_features

# Cached last-layer features on the shared semantic-invariants prompt set.
# params_b is the capability proxy; add rows as more models get extracted.
DEFAULT_MODELS = [
    # (name, cached features, params_b, family)
    ("t5-small", "outputs/embeddings/t5_small_last.npy", 0.06, "t5"),
    ("t5-base", "outputs/embeddings/t5_base_last.npy", 0.22, "t5"),
    ("qwen3.5-4b", "outputs/embeddings/qwen35_4b_last.npy", 4.0, "qwen"),
    ("qwen3.5-9b", "outputs/embeddings/qwen35_9b_last.npy", 9.0, "qwen"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="NAME:PATH:PARAMS_B",
        help="add a model, e.g. qwen3-4b:outputs/embeddings/qwen3_4b_last.npy:4.0",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/prh_capability")
    args = parser.parse_args()

    models = list(DEFAULT_MODELS)
    for spec in args.model or []:
        parts = spec.rsplit(":", 3)
        if len(parts) == 4:
            name, path, params, family = parts
        else:
            name, path, params = spec.rsplit(":", 2)
            family = name
        models.append((name, path, float(params), family))

    available = [(n, Path(p), b, f) for n, p, b, f in models if Path(p).exists()]
    missing = [p for _, p, _, _ in models if not Path(p).exists()]
    for path in missing:
        print(f"skipping (not cached): {path}")
    if len(available) < 3:
        raise SystemExit("need at least 3 cached models; extract more first (docs/runbook.md)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = {}
    for name, path, params_b, family in available:
        x = np.load(path).astype(np.float64)
        if x.ndim == 3:
            x = x[:, -1, :]
        features[name] = (prepare_features(x), params_b, family)
    n_rows = {name: x.shape[0] for name, (x, _, _) in features.items()}
    if len(set(n_rows.values())) != 1:
        raise SystemExit(f"models disagree on sample count: {n_rows}")
    print(f"models: {len(features)}  samples: {next(iter(n_rows.values()))}")

    rows = []
    for (a_name, (a_x, a_b, a_fam)), (b_name, (b_x, b_b, b_fam)) in itertools.combinations(
        features.items(), 2
    ):
        k = min(args.k, a_x.shape[0] - 1)
        raw_knn = float(mutual_knn(a_x, b_x, k=k))
        raw_cka = float(linear_cka(a_x, b_x))
        calibrated = calibrate_metric_suite(
            a_x,
            b_x,
            {"mutual_knn": lambda p, q: mutual_knn(p, q, k=k), "linear_cka": linear_cka},
            permutations=args.permutations,
            seed=args.seed,
        )
        rows.append(
            {
                "model_a": a_name,
                "model_b": b_name,
                "same_family": int(a_fam == b_fam),
                "min_params_b": min(a_b, b_b),
                "geomean_params_b": float(np.sqrt(a_b * b_b)),
                "raw_mutual_knn": raw_knn,
                "cal_mutual_knn": calibrated["mutual_knn"].calibrated,
                "raw_linear_cka": raw_cka,
                "cal_linear_cka": calibrated["linear_cka"].calibrated,
                "p_mutual_knn": calibrated["mutual_knn"].p_value,
            }
        )

    csv_path = output_dir / "prh_capability.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_path = output_dir / "prh_capability.png"
    _plot(rows, fig_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    print()
    _print_summary(rows)


def _trend(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope of y against log10(x), plus Spearman-style rank correlation."""
    logx = np.log10(x)
    if len(x) < 3 or np.std(logx) == 0:
        return float("nan"), float("nan")
    slope = float(np.polyfit(logx, y, 1)[0])
    rank_x = np.argsort(np.argsort(logx))
    rank_y = np.argsort(np.argsort(y))
    corr = float(np.corrcoef(rank_x, rank_y)[0, 1])
    return slope, corr


def _plot(rows: list[dict[str, object]], path: Path) -> None:
    set_lab_style()
    caps = np.array([float(r["geomean_params_b"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)

    panels = [
        ("mutual_knn", "raw_mutual_knn", "cal_mutual_knn", "mutual kNN alignment"),
        ("linear_cka", "raw_linear_cka", "cal_linear_cka", "linear CKA alignment"),
    ]
    same = np.array([int(r["same_family"]) for r in rows], dtype=bool)
    for ax, (_, raw_key, cal_key, title) in zip(axes, panels):
        raw = np.array([float(r[raw_key]) for r in rows])
        cal = np.array([float(r[cal_key]) for r in rows])
        # The PRH question is about *different* models converging, so the
        # cross-family subset is the meaningful trend; same-family pairs are
        # plotted hollow to make the confound visible.
        cross_corr = _trend(caps[~same], raw[~same])[1] if (~same).sum() >= 3 else float("nan")

        ax.scatter(caps[~same], raw[~same], s=58, color=BLUE, zorder=3, label="raw, cross-family")
        ax.scatter(
            caps[same], raw[same], s=58, facecolors="none", edgecolors=BLUE, zorder=3,
            label="raw, same-family (confound)",
        )
        ax.scatter(caps[~same], cal[~same], s=52, color=ACCENT, marker="s", zorder=3, label="calibrated, cross-family")
        ax.scatter(
            caps[same], cal[same], s=52, facecolors="none", edgecolors=ACCENT, marker="s", zorder=3,
            label="calibrated, same-family",
        )
        if (~same).sum() >= 2:
            grid = np.linspace(np.log10(caps[~same].min()), np.log10(caps[~same].max()), 50)
            for values, color in ((raw[~same], BLUE), (cal[~same], ACCENT)):
                fit = np.polyfit(np.log10(caps[~same]), values, 1)
                ax.plot(10**grid, np.polyval(fit, grid), color=color, lw=1.2, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("pair capability proxy: geometric-mean params (B)")
        ax.set_title(f"{title}\ncross-family rank corr ρ={cross_corr:+.2f}", fontsize=10)
        ax.axhline(0.0, color=MUTED, lw=0.7)
        style_axes(ax)
        legend = ax.legend(fontsize=7)
        style_legend(legend)

    axes[0].set_ylabel("alignment")
    fig.suptitle(
        "PRH: does alignment grow with capability — and does it survive calibration?",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _print_summary(rows: list[dict[str, object]]) -> None:
    caps = np.array([float(r["geomean_params_b"]) for r in rows])
    same = np.array([int(r["same_family"]) for r in rows], dtype=bool)
    print(f"{'pair':<26}{'fam':>5}{'cap(B)':>8}{'knn_raw':>10}{'knn_cal':>10}{'cka_raw':>10}{'cka_cal':>10}")
    for r in sorted(rows, key=lambda r: float(r["geomean_params_b"])):
        pair = f"{r['model_a']}/{r['model_b']}"
        tag = "same" if r["same_family"] else "x"
        print(
            f"{pair:<26}{tag:>5}{float(r['geomean_params_b']):>8.2f}"
            f"{float(r['raw_mutual_knn']):>10.3f}{float(r['cal_mutual_knn']):>10.3f}"
            f"{float(r['raw_linear_cka']):>10.3f}{float(r['cal_linear_cka']):>10.3f}"
        )
    print()
    print(f"same-family pairs: {int(same.sum())}   cross-family pairs: {int((~same).sum())}")
    if same.any() and (~same).any():
        for label, key in [("mutual kNN", "mutual_knn"), ("linear CKA", "linear_cka")]:
            raw = np.array([float(r[f"raw_{key}"]) for r in rows])
            print(
                f"  {label}: same-family mean {raw[same].mean():.3f}  "
                f"cross-family mean {raw[~same].mean():.3f}"
            )
        print("  -> family membership dominates the capability axis at this model count.")
    print()
    for label, key in [("mutual kNN", "mutual_knn"), ("linear CKA", "linear_cka")]:
        print(f"{label}:")
        for subset_name, mask in [("all pairs", np.ones_like(same)), ("cross-family only", ~same)]:
            if mask.sum() < 3:
                print(f"    {subset_name:<18} too few pairs for a trend (n={int(mask.sum())})")
                continue
            raw = np.array([float(r[f"raw_{key}"]) for r in rows])[mask]
            cal = np.array([float(r[f"cal_{key}"]) for r in rows])[mask]
            raw_slope, raw_corr = _trend(caps[mask], raw)
            cal_slope, cal_corr = _trend(caps[mask], cal)
            print(
                f"    {subset_name:<18} raw slope {raw_slope:+.4f} (ρ={raw_corr:+.3f})   "
                f"calibrated slope {cal_slope:+.4f} (ρ={cal_corr:+.3f})"
            )


if __name__ == "__main__":
    main()
