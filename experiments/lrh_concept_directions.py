"""µ1 reduced reproduction: concept directions and the causal inner product.

Park, Choe & Veitch (2024), "The Linear Representation Hypothesis and the
Geometry of Large Language Models" (arXiv:2311.03658), argue that the choice
of inner product is *part of* the hypothesis: under the **causal inner
product** — whitening by the unembedding covariance — causally separable
concepts become approximately orthogonal, which is what makes a single
direction serve as both probe and steering vector.

This reproduces that central geometric result on a different model family
than the paper (they use LLaMA-2; this uses whatever `--model` you point it
at, default Qwen3.5-4B), using the paper's own 27 counterfactual word-pair
sets fetched into `papers/linear_rep_geometry-main/word_pairs/`.

What is reproduced: concept directions from counterfactual pairs, and the
Euclidean-vs-causal orthogonality comparison (their Figure 3 story). What is
not: measurement and intervention experiments (their Figures 4 and Table 1),
which need generation. The recovered geometry result is kept separate from
those unreproduced causal halves.

The headline number is **mean |off-diagonal| similarity** across concept
pairs: lower means closer to mutual orthogonality. The paper's claim predicts
causal < Euclidean. A random-direction control gives the floor that any
high-dimensional set of directions achieves for free.

Run:
    python3 experiments/lrh_concept_directions.py
    python3 experiments/lrh_concept_directions.py --model qwen35-9b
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

from repconvlab.model_registry import resolve_model_id
from repconvlab.plot_style import BORDER, INK, MUTED, set_lab_style, style_axes

WORD_PAIR_DIR = Path("papers/linear_rep_geometry-main/word_pairs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen35-4b")
    parser.add_argument("--word-pairs", default=str(WORD_PAIR_DIR))
    parser.add_argument("--min-pairs", type=int, default=8, help="skip concepts with fewer usable pairs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/lrh_concept_directions")
    args = parser.parse_args()
    if not Path(args.word_pairs).is_dir():
        raise SystemExit(
            f"missing {args.word_pairs}. linear_rep_geometry publishes no licence, so it "
            "is not redistributed here.\nRun: python3 scripts/fetch_papers.py --source"
        )

    pair_dir = Path(args.word_pairs)
    if not pair_dir.exists():
        raise SystemExit(f"word-pair directory not found: {pair_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gamma, token_of = _load_unembeddings(args.model)
    print(f"unembedding matrix: {gamma.shape}")

    concepts = _concept_directions(pair_dir, gamma, token_of, min_pairs=args.min_pairs)
    if len(concepts) < 2:
        raise SystemExit("not enough concepts survived tokenization; try another model")
    names = sorted(concepts)
    directions = np.stack([concepts[n] for n in names])
    print(f"concepts with >= {args.min_pairs} single-token pairs: {len(names)}")

    whitener = _inverse_sqrt_covariance(gamma)
    causal = directions @ whitener

    sim_euclid = _cosine_matrix(directions)
    sim_causal = _cosine_matrix(causal)
    rng = np.random.default_rng(args.seed)
    sim_random = _cosine_matrix(rng.normal(size=directions.shape))

    stats = {
        "euclidean": _offdiag_stats(sim_euclid),
        "causal": _offdiag_stats(sim_causal),
        "random_control": _offdiag_stats(sim_random),
    }

    csv_path = output_dir / "concept_orthogonality.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["inner_product", "mean_abs_offdiag", "max_abs_offdiag", "n_concepts"])
        for key, (mean_abs, max_abs) in stats.items():
            writer.writerow([key, f"{mean_abs:.4f}", f"{max_abs:.4f}", len(names)])

    fig_path = output_dir / "concept_orthogonality.png"
    _plot(sim_euclid, sim_causal, names, stats, args.model, fig_path)

    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    print()
    print("mean |off-diagonal| similarity (lower = closer to orthogonal):")
    for key, (mean_abs, max_abs) in stats.items():
        print(f"  {key:<16} {mean_abs:.4f}   (max {max_abs:.4f})")
    ratio = stats["euclidean"][0] / stats["causal"][0] if stats["causal"][0] > 0 else float("nan")
    print()
    print(f"causal inner product reduces mean |off-diagonal| by {ratio:.2f}x")


def _load_unembeddings(model_alias: str) -> tuple[np.ndarray, dict[str, int]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise SystemExit(
            "This experiment needs the open-model dependencies: "
            "python3 -m pip install -r requirements.txt"
        ) from exc

    model_id = resolve_model_id(model_alias)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    # .float() first: bfloat16 has no numpy equivalent.
    weight = model.get_output_embeddings().weight.detach().float().cpu().numpy().astype(np.float64)
    vocab = tokenizer.get_vocab()
    del model
    return weight, vocab


def _concept_directions(
    pair_dir: Path, gamma: np.ndarray, vocab: dict[str, int], *, min_pairs: int
) -> dict[str, np.ndarray]:
    """Mean counterfactual difference per concept, restricted to single tokens."""
    concepts: dict[str, np.ndarray] = {}
    for path in sorted(pair_dir.glob("*.txt")):
        diffs = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            left, right = (_single_token_id(w, vocab) for w in parts)
            if left is None or right is None:
                continue
            diffs.append(gamma[right] - gamma[left])
        if len(diffs) >= min_pairs:
            direction = np.mean(diffs, axis=0)
            norm = np.linalg.norm(direction)
            if norm > 0:
                concepts[path.stem.strip("[]")] = direction / norm
    return concepts


def _single_token_id(word: str, vocab: dict[str, int]) -> int | None:
    """Token id for the word as a standalone leading-space token, else None."""
    for candidate in (f"Ġ{word.strip()}", word.strip()):
        token_id = vocab.get(candidate)
        if token_id is not None:
            return token_id
    return None


def _inverse_sqrt_covariance(gamma: np.ndarray) -> np.ndarray:
    """Whitening matrix Cov(gamma)^(-1/2), the causal inner product's metric."""
    centered = gamma - gamma.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / centered.shape[0]
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, 1e-10, None)
    return eigvecs @ np.diag(eigvals**-0.5) @ eigvecs.T


def _cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    normed = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return normed @ normed.T


def _offdiag_stats(sim: np.ndarray) -> tuple[float, float]:
    mask = ~np.eye(sim.shape[0], dtype=bool)
    values = np.abs(sim[mask])
    return float(values.mean()), float(values.max())


def _plot(
    sim_euclid: np.ndarray,
    sim_causal: np.ndarray,
    names: list[str],
    stats: dict[str, tuple[float, float]],
    model: str,
    path: Path,
) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    panels = [
        (sim_euclid, "Euclidean inner product", stats["euclidean"][0]),
        (sim_causal, "Causal inner product (whitened)", stats["causal"][0]),
    ]
    for ax, (sim, title, mean_abs) in zip(axes, panels):
        im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=6.5, color=INK)
        ax.set_yticklabels(names, fontsize=6.5, color=INK)
        ax.set_title(f"{title}\nmean |off-diag| = {mean_abs:.3f}", fontsize=10, color=INK)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"LRH concept directions on {model}: does whitening orthogonalize concepts?",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
