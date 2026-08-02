"""µ2 depth reproduction: contextual polytopes across two model families.

The canonical reduced run uses one model's unembedding table.  This appendix
uses contextual final-token states from GPT-2 and Qwen2.5, applies the
leave-one-child-out hierarchy test, and evaluates three simplex diagnostics:
effective dimension, pairwise-distance equality, and equiangularity.
"""

from __future__ import annotations

import argparse
import csv
import os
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

from categorical_geometry import _wordnet_hierarchy
from repconvlab.model_registry import require_cached
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, set_lab_style, style_axes, style_legend


MODELS = (
    ("gpt2", "openai-community/gpt2"),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-parents", type=int, default=12)
    parser.add_argument("--min-members", type=int, default=4)
    parser.add_argument("--max-members", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/categorical_contextual_depth")
    args = parser.parse_args()

    hierarchy = _wordnet_hierarchy(max_parents=80, min_members=args.min_members)
    rows = []
    for model_name, model_id in MODELS:
        model_rows = _run_model(
            model_name,
            model_id,
            hierarchy,
            max_parents=args.max_parents,
            min_members=args.min_members,
            max_members=args.max_members,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        rows.extend(model_rows)
        print(f"{model_name}: {len(model_rows)} metric rows")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "categorical_contextual_depth.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output_dir / "categorical_contextual_depth.png")
    print(f"Wrote {csv_path}")
    for model_name, _ in MODELS:
        sub = [r for r in rows if r["model"] == model_name]
        for metric in ("hierarchy_abs_cos", "spread_ratio", "distance_cv", "simplex_gram_error"):
            values = [float(r["value"]) for r in sub if r["metric"] == metric]
            controls = [float(r["control"]) for r in sub if r["metric"] == metric]
            print(f"{model_name:<14} {metric:<20} {np.mean(values):.3f} vs control {np.mean(controls):.3f}")


def _run_model(model_name, model_id, hierarchy, *, max_parents, min_members, max_members, batch_size, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require_cached(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    selected = []
    for parent, children in hierarchy.items():
        kept = {}
        for child, members in children.items():
            words = [word for word in members if _is_single(tokenizer, word)][:max_members]
            if len(words) >= min_members:
                kept[child] = words
        if len(kept) >= 2:
            selected.append((parent, kept))
        if len(selected) >= max_parents:
            break
    prompts, keys = [], []
    for parent, children in selected:
        for child, words in children.items():
            for word in words:
                prompts.append(f"Consider the category {child}. One concrete example is {word}")
                keys.append((parent, child, word))
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32).eval()
    vectors = _hidden(model, tokenizer, prompts, batch_size)
    del model
    grouped = {}
    for key, vector in zip(keys, vectors):
        grouped.setdefault(key[:2], []).append(vector)
    grouped = {key: np.stack(value) for key, value in grouped.items()}

    rng = np.random.default_rng(seed)
    pool = np.concatenate(list(grouped.values()))
    rows = []
    for parent, children in selected:
        child_names = [child for child in children if (parent, child) in grouped]
        for child in child_names:
            vecs = grouped[(parent, child)]
            siblings = [grouped[(parent, other)] for other in child_names if other != child]
            sibling_mean = np.concatenate(siblings).mean(0)
            child_mean = vecs.mean(0)
            hierarchy_value = abs(_cos(child_mean - sibling_mean, sibling_mean))
            other_parent, other_child = list(grouped)[int(rng.integers(len(grouped)))]
            unrelated = grouped[(other_parent, other_child)].mean(0)
            hierarchy_control = abs(_cos(child_mean - unrelated, unrelated))
            metrics = _simplex_metrics(vecs)
            idx = rng.choice(pool.shape[0], size=vecs.shape[0], replace=False)
            controls = _simplex_metrics(pool[idx])
            rows.append(_row(model_name, parent, child, "hierarchy_abs_cos", hierarchy_value, hierarchy_control, len(vecs)))
            for metric, value in metrics.items():
                rows.append(_row(model_name, parent, child, metric, value, controls[metric], len(vecs)))
    return rows


def _row(model, parent, child, metric, value, control, n):
    return {"model": model, "parent": parent, "child": child, "metric": metric, "value": value, "control": control, "n_members": n}


def _is_single(tokenizer, word: str) -> bool:
    return len(tokenizer.encode(" " + word, add_special_tokens=False)) == 1


def _hidden(model, tokenizer, prompts, batch_size):
    import torch

    rows = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            tokens = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=64)
            out = model(**tokens, output_hidden_states=True)
            rows.append(out.hidden_states[-1][:, -1].detach().float().numpy())
    return np.concatenate(rows)


def _simplex_metrics(vecs: np.ndarray) -> dict[str, float]:
    centered = vecs - vecs.mean(0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular**2
    spread = float((power.sum() ** 2) / max((power**2).sum(), 1e-12) / max(vecs.shape[0] - 1, 1))
    dist = np.sqrt(np.maximum(((vecs[:, None] - vecs[None, :]) ** 2).sum(2), 0))
    tri = dist[np.triu_indices(vecs.shape[0], 1)]
    distance_cv = float(tri.std() / max(tri.mean(), 1e-12))
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
    gram = unit @ unit.T
    target = np.full_like(gram, -1.0 / max(vecs.shape[0] - 1, 1))
    np.fill_diagonal(target, 1.0)
    gram_error = float(np.sqrt(np.mean((gram - target) ** 2)))
    return {"spread_ratio": spread, "distance_cv": distance_cv, "simplex_gram_error": gram_error}


def _cos(a, b) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _plot(rows, path: Path) -> None:
    set_lab_style()
    metrics = ("hierarchy_abs_cos", "spread_ratio", "distance_cv", "simplex_gram_error")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    colors = {"gpt2": BLUE, "qwen2.5-1.5b": ACCENT}
    for ax, metric in zip(axes, metrics):
        for model, _ in MODELS:
            sub = [r for r in rows if r["model"] == model and r["metric"] == metric]
            ax.scatter([np.mean([float(r["control"]) for r in sub])], [np.mean([float(r["value"]) for r in sub])], s=65, color=colors[model], label=model)
        low, high = ax.get_xlim()
        lo, hi = min(low, ax.get_ylim()[0]), max(high, ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], "--", color=MUTED, lw=0.8)
        ax.set_xlabel("matched pooled control")
        ax.set_ylabel("category/hierarchy")
        ax.set_title(metric.replace("_", " "), fontsize=9)
        style_axes(ax)
    legend = axes[-1].legend(fontsize=8)
    style_legend(legend)
    fig.suptitle("Contextual categorical geometry across GPT-2 and Qwen2.5", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
