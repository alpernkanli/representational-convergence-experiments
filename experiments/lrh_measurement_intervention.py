"""µ1 depth reproduction: contextual measurement and causal steering.

Uses the authors' paired multilingual contexts and word-pair directions, then
adds the learned male->female direction to real next-token states.  The
measurement asks whether the matching language direction separates paired
context populations.  The intervention asks whether a semantic direction
moves ``queen`` relative to ``king`` more than a same-norm random edit.

Two intervention arms are recorded, and only the second is evidence:

``intervention_readout``
    Adds the direction to the final hidden state and reads the result through
    the unembedding.  The direction is itself built from unembedding rows, so
    the queen-minus-king logit gap it produces is close to arithmetically
    guaranteed: the edit and the readout are the same matrix.  Kept as a
    labelled self-consistency check, not as support for the hypothesis.

``intervention_causal``
    Adds the same direction to the residual stream at an intermediate block
    and lets the remaining blocks run.  The edit has to survive real
    computation before it reaches the logits, so a positive excess over the
    same-norm random control is informative.

This runs on a cached open Qwen model rather than the paper's LLaMA-2.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repconvlab.model_registry import require_cached
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, set_lab_style, style_axes, style_legend


KING_PROMPTS = (
    "Long live the",
    "The lion is the",
    "In the hierarchy of medieval society, the highest rank was the",
    "Arthur was a legendary",
    "He was known as the warrior",
    "In a monarchy, the ruler is usually a",
    "He sat on the throne, the",
    "A sovereign ruler in a monarchy is often a",
    "His domain was vast, for he was a",
    "The lion, in many cultures, is considered the",
    "He wore a crown, signifying he was the",
    "A male sovereign who reigns over a kingdom is a",
    "Every kingdom has its ruler, typically a",
    "The prince matured and eventually became the",
    "In the deck of cards, alongside the queen is the",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen25-1.5b")
    parser.add_argument("--context-pairs", type=int, default=24)
    parser.add_argument("--contexts-per-word", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--inject-layer",
        type=int,
        default=None,
        help="block index for the causal arm; default is mid-depth",
    )
    parser.add_argument("--output-dir", default="outputs/lrh_measurement_intervention")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = require_cached(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float32
    ).eval()
    gamma = model.get_output_embeddings().weight.detach().float()

    rows = []
    pair_dir = ROOT / "papers/linear_rep_geometry-main/paired_contexts"
    word_dir = ROOT / "papers/linear_rep_geometry-main/word_pairs"
    if not pair_dir.is_dir() or not word_dir.is_dir():
        raise SystemExit(
            "missing papers/linear_rep_geometry-main. It publishes no licence, so it is "
            "not redistributed here.\nRun: python3 scripts/fetch_papers.py --source"
        )
    for path in sorted(pair_dir.glob("*.jsonl")):
        lang0, lang1 = path.stem.split("-")
        direction = _word_direction(tokenizer, gamma, word_dir, lang0, lang1)
        contexts0, contexts1 = _paired_contexts(path, args.context_pairs, args.contexts_per_word)
        h0 = _hidden(model, tokenizer, contexts0, args.batch_size)
        h1 = _hidden(model, tokenizer, contexts1, args.batch_size)
        s0 = (h0 @ direction).numpy()
        s1 = (h1 @ direction).numpy()
        rows.append(
            {
                "test": "measurement",
                "pair": path.stem,
                "layer": "final",
                "alpha": "",
                "n": len(s0),
                "value": float(np.mean(s1 > s0)),
                "control": 0.5,
                "effect": float((s1 - s0).mean() / max((s1 - s0).std(), 1e-12)),
            }
        )
        print(f"{path.stem}: paired accuracy={np.mean(s1 > s0):.3f}, standardized gap={rows[-1]['effect']:+.3f}")

    semantic = _concept_direction(tokenizer, gamma, word_dir / "[male - female].txt")
    hidden = _hidden(model, tokenizer, list(KING_PROMPTS), args.batch_size)
    king = _single_id(tokenizer, "king")
    queen = _single_id(tokenizer, "queen")
    if king is None or queen is None:
        raise SystemExit("king/queen are not single tokens for this tokenizer")
    rng = np.random.default_rng(args.seed)
    random = torch.tensor(rng.normal(size=semantic.shape), dtype=semantic.dtype)
    random = random / random.norm().clamp_min(1e-12)
    semantic = semantic / semantic.norm().clamp_min(1e-12)
    alphas = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    scale = hidden.norm(dim=1).mean() / np.sqrt(hidden.shape[1])
    print("\nreadout arm (self-consistency check: edit and readout share the unembedding)")
    for alpha in alphas:
        sem_logits = model.get_output_embeddings()(hidden + alpha * scale * semantic)
        ctl_logits = model.get_output_embeddings()(hidden + alpha * scale * random)
        sem_gap = (sem_logits[:, queen] - sem_logits[:, king]).detach().numpy()
        ctl_gap = (ctl_logits[:, queen] - ctl_logits[:, king]).detach().numpy()
        rows.append(
            {
                "test": "intervention_readout",
                "pair": "male-female: king->queen",
                "layer": "final",
                "alpha": alpha,
                "n": len(KING_PROMPTS),
                "value": float(sem_gap.mean()),
                "control": float(ctl_gap.mean()),
                "effect": float((sem_gap - ctl_gap).mean()),
            }
        )
        print(f"alpha={alpha:>4}: queen-king semantic={sem_gap.mean():+.3f}, random={ctl_gap.mean():+.3f}")

    blocks = _blocks(model)
    layer = args.inject_layer if args.inject_layer is not None else len(blocks) // 2
    if not 0 <= layer < len(blocks):
        raise SystemExit(f"--inject-layer must be in [0, {len(blocks) - 1}]")
    mid = _hidden(model, tokenizer, list(KING_PROMPTS), args.batch_size, layer=layer + 1)
    mid_scale = mid.norm(dim=1).mean() / np.sqrt(mid.shape[1])
    print(f"\ncausal arm (inject at block {layer} of {len(blocks)}, {len(blocks) - layer - 1} blocks run after the edit)")
    for alpha in alphas:
        sem_gap = _steered_gap(
            model, tokenizer, blocks[layer], alpha * mid_scale * semantic, king, queen, args.batch_size
        )
        ctl_gap = _steered_gap(
            model, tokenizer, blocks[layer], alpha * mid_scale * random, king, queen, args.batch_size
        )
        rows.append(
            {
                "test": "intervention_causal",
                "pair": "male-female: king->queen",
                "layer": layer,
                "alpha": alpha,
                "n": len(KING_PROMPTS),
                "value": float(sem_gap.mean()),
                "control": float(ctl_gap.mean()),
                "effect": float((sem_gap - ctl_gap).mean()),
            }
        )
        print(f"alpha={alpha:>4}: queen-king semantic={sem_gap.mean():+.3f}, random={ctl_gap.mean():+.3f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "lrh_measurement_intervention.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output_dir / "lrh_measurement_intervention.png")
    print(f"Wrote {csv_path}")


def _single_id(tokenizer, word: str) -> int | None:
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    return int(ids[0]) if len(ids) == 1 else None


def _concept_direction(tokenizer, gamma, path: Path):
    diffs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        left, right = (_single_id(tokenizer, word) for word in parts)
        if left is not None and right is not None:
            diffs.append(gamma[right] - gamma[left])
    if not diffs:
        raise SystemExit(f"no single-token pairs survived in {path}")
    return sum(diffs) / len(diffs)


def _word_direction(tokenizer, gamma, word_dir: Path, lang0: str, lang1: str):
    names = {"en": "English", "fr": "French", "de": "German", "es": "Spanish"}
    direct = word_dir / f"[{names[lang0]} - {names[lang1]}].txt"
    reverse = word_dir / f"[{names[lang1]} - {names[lang0]}].txt"
    if direct.exists():
        return _concept_direction(tokenizer, gamma, direct)
    if reverse.exists():
        return -_concept_direction(tokenizer, gamma, reverse)
    raise SystemExit(f"missing word direction for {lang0}-{lang1}")


def _paired_contexts(path: Path, n_pairs: int, per_word: int) -> tuple[list[str], list[str]]:
    left, right = [], []
    for line in path.read_text(encoding="utf-8").splitlines()[:n_pairs]:
        row = json.loads(line)
        for text in row["contexts0"][:per_word]:
            left.append(_remove_suffix(text, row["word0"]))
        for text in row["contexts1"][:per_word]:
            right.append(_remove_suffix(text, row["word1"]))
    n = min(len(left), len(right))
    return left[:n], right[:n]


def _remove_suffix(text: str, word: str) -> str:
    stripped = text.rstrip()
    return stripped[: -len(word)].rstrip() if stripped.endswith(word) else stripped


def _hidden(model, tokenizer, texts: list[str], batch_size: int, layer: int = -1):
    """Last-token states at ``layer`` of ``hidden_states`` (0 = embeddings)."""
    import torch

    batches = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            out = model(**tokens, output_hidden_states=True)
            batches.append(out.hidden_states[layer][:, -1].detach().float())
    return torch.cat(batches)


def _blocks(model):
    """The transformer block list, for Qwen/LLaMA-style and GPT-2-style models."""
    for attr in ("model.layers", "transformer.h", "gpt_neox.layers"):
        node = model
        for part in attr.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if node is not None:
            return node
    raise SystemExit(f"cannot locate transformer blocks on {type(model).__name__}")


def _steered_gap(model, tokenizer, block, delta, king: int, queen: int, batch_size: int):
    """Add ``delta`` to the last-token residual stream at ``block``, then finish
    the forward pass and read the queen-minus-king logit gap from the output."""
    import torch

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            hidden[:, -1] = hidden[:, -1] + delta.to(hidden.dtype)
            return (hidden,) + output[1:]
        hidden = output.clone()
        hidden[:, -1] = hidden[:, -1] + delta.to(hidden.dtype)
        return hidden

    handle = block.register_forward_hook(hook)
    gaps = []
    try:
        with torch.no_grad():
            for start in range(0, len(KING_PROMPTS), batch_size):
                tokens = tokenizer(
                    list(KING_PROMPTS)[start : start + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                )
                logits = model(**tokens).logits[:, -1].detach().float()
                gaps.append((logits[:, queen] - logits[:, king]).numpy())
    finally:
        handle.remove()
    return np.concatenate(gaps)


def _plot(rows, path: Path) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    measurement = [row for row in rows if row["test"] == "measurement"]
    axes[0].bar([row["pair"] for row in measurement], [row["value"] for row in measurement], color=BLUE)
    axes[0].axhline(0.5, color=MUTED, ls="--", label="chance")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("paired direction accuracy")
    axes[0].set_title("Contextual language measurement")
    style_axes(axes[0])
    causal = [row for row in rows if row["test"] == "intervention_causal"]
    readout = [row for row in rows if row["test"] == "intervention_readout"]
    layer = causal[0]["layer"] if causal else "?"
    axes[1].plot([float(row["alpha"]) for row in causal], [row["value"] for row in causal], "o-", color=ACCENT, label=f"semantic, injected at block {layer}")
    axes[1].plot([float(row["alpha"]) for row in causal], [row["control"] for row in causal], "s--", color=MUTED, label="same-norm random, same block")
    axes[1].plot([float(row["alpha"]) for row in readout], [row["value"] for row in readout], "^:", color=BLUE, alpha=.55, label="readout arm (not evidence)")
    axes[1].set_xlabel("intervention strength")
    axes[1].set_ylabel("mean queen − king logit")
    axes[1].set_title("Concept-direction steering")
    legend = axes[1].legend(fontsize=8)
    style_axes(axes[1])
    style_legend(legend)
    fig.suptitle("LRH depth reproduction: measurement and intervention", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
