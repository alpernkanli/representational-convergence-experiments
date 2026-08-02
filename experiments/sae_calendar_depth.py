"""µ3 depth reproduction: real SAE cluster search plus causal subspace patching.

Loads the public GPT-2 layer-7 SAE used by Engels et al. and the exact 1,000
spectral clusters vendored with their repository.  It then:

1. searches the clusters on independently generated weekday/month contexts,
   reporting the rank of the paper's disclosed clusters (138 and 251);
2. patches only the corresponding decoder subspace at the calendar-token
   position and measures movement toward a counterfactual calendar answer
   against a same-norm random-direction control.

This validates an author-provided discovery rather than retraining the SAE
over 300M tokens.  The search and causal test are freshly executed here.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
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
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, set_lab_style, style_axes, style_legend


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
TEMPLATES = (
    "Today is {word}",
    "The date falls on {word}",
    "I wrote {word}",
    "The schedule says {word}",
    "We meet on {word}",
    "The answer is {word}",
)
SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
SAE_FILE = "blocks.7.hook_resid_pre/sae_weights.safetensors"
CLUSTERS = ROOT / "papers/MultiDimensionalFeatures-main/sae_multid_feature_discovery/gpt-2_layer_7_clusters_spectral_n1000.pkl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sae", default="outputs/models/gpt2_layer7_sae.safetensors")
    parser.add_argument("--patch-examples", type=int, default=24)
    parser.add_argument("--strengths", type=float, nargs="*", default=(0.5, 1.0, 2.0, 4.0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/sae_calendar_depth")
    args = parser.parse_args()

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sae_path = Path(args.sae)
    if not sae_path.exists():
        downloaded = hf_hub_download(SAE_REPO, SAE_FILE)
        sae_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the HF cache as source of truth; no duplicate 151MB copy.
        sae_path = Path(downloaded)
    weights = load_file(str(sae_path))
    w_enc, b_enc, w_dec, b_dec = _sae_tensors(weights)
    clusters = pickle.load(CLUSTERS.open("rb"))
    if not CLUSTERS.exists():
        raise SystemExit(
            f"missing {CLUSTERS.relative_to(ROOT)}\n"
            "This lab hosts no upstream material.\n"
            "Run: python3 scripts/fetch_papers.py --source"
        )
    require_cached("openai-community/gpt2")
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2", local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", local_files_only=True, dtype=torch.float32).eval()

    prompts, kinds, labels = [], [], []
    for kind, words in (("weekdays", WEEKDAYS), ("months", MONTHS)):
        for label, word in enumerate(words):
            for template in TEMPLATES:
                prompts.append(template.format(word=word))
                kinds.append(kind)
                labels.append(label)
    hidden = _layer7_hidden(model, tokenizer, prompts)
    acts = torch.relu((hidden - b_dec) @ w_enc + b_enc).numpy()

    search_rows, scores = _cluster_search(acts, np.array(kinds), clusters)
    rng = np.random.default_rng(args.seed)
    patch_rows = []
    for kind, words, cluster_id in (("weekdays", WEEKDAYS, 138), ("months", MONTHS, 251)):
        means = _label_means(hidden.numpy(), np.array(kinds), np.array(labels), kind, len(words))
        decoder = w_dec[clusters[cluster_id]].numpy()
        basis, _ = np.linalg.qr(decoder.T)
        for index in range(min(args.patch_examples, len(words) * 3)):
            source = index % len(words)
            duration = 1 + (index // len(words))
            shift = 1
            original = (source + duration) % len(words)
            counterfactual = (source + shift + duration) % len(words)
            prompt = f"{duration} {'days' if kind == 'weekdays' else 'months'} from {words[source]} is"
            delta = (means[(source + shift) % len(words)] - means[source]) @ basis @ basis.T
            for strength in args.strengths:
                result = _patch_once(
                    model,
                    tokenizer,
                    prompt,
                    words[source],
                    words[original],
                    words[counterfactual],
                    strength * delta,
                    rng,
                )
                patch_rows.append(
                    {
                        "test": "causal_patch",
                        "kind": kind,
                        "cluster_id": cluster_id,
                        "rank": "",
                        "strength": strength,
                        "value": result["semantic_delta"],
                        "control": result["random_delta"],
                        "n": 1,
                    }
                )

    rows = search_rows + patch_rows
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sae_calendar_depth.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output_dir / "sae_calendar_depth.png")
    print(f"Wrote {csv_path}")
    for row in search_rows:
        print(f"{row['kind']}: paper cluster {row['cluster_id']} rank {row['rank']}/1000, selectivity={row['value']:+.3f}")
    for kind in ("weekdays", "months"):
        sub = [r for r in patch_rows if r["kind"] == kind]
        grouped = {
            strength: [r for r in sub if float(r["strength"]) == strength]
            for strength in args.strengths
        }
        best = max(grouped, key=lambda strength: np.mean([r["value"] - r["control"] for r in grouped[strength]]))
        chosen = grouped[best]
        print(f"{kind}: best strength={best:g}, semantic={np.mean([r['value'] for r in chosen]):+.3f}, random={np.mean([r['control'] for r in chosen]):+.3f}")


def _sae_tensors(weights):
    keys = set(weights)
    def get(*names):
        for name in names:
            if name in weights:
                return weights[name].float()
        raise KeyError(f"none of {names} in SAE keys {sorted(keys)}")
    return (
        get("W_enc", "encoder.weight").T if get("W_enc", "encoder.weight").shape[0] != 768 else get("W_enc", "encoder.weight"),
        get("b_enc", "encoder.bias"),
        get("W_dec", "decoder.weight").T if get("W_dec", "decoder.weight").shape[1] != 768 else get("W_dec", "decoder.weight"),
        get("b_dec", "decoder.bias"),
    )


def _layer7_hidden(model, tokenizer, prompts):
    import torch
    rows = []
    with torch.no_grad():
        for start in range(0, len(prompts), 16):
            tokens = tokenizer(prompts[start : start + 16], return_tensors="pt", padding=True)
            out = model(**tokens, output_hidden_states=True)
            rows.append(out.hidden_states[7][:, -1].detach().float())
    return torch.cat(rows)


def _cluster_search(acts: np.ndarray, kinds: np.ndarray, clusters) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    scores = {}
    for kind in ("weekdays", "months"):
        target = kinds == kind
        values = np.array([
            acts[target][:, features].mean() - acts[~target][:, features].mean()
            if features else -np.inf
            for features in clusters.values()
        ])
        scores[kind] = values
    rows = []
    for kind, cluster_id in (("weekdays", 138), ("months", 251)):
        order = np.argsort(-scores[kind])
        rank = int(np.flatnonzero(order == cluster_id)[0]) + 1
        decoder_size = len(clusters[cluster_id])
        rows.append(
            {
                "test": "sae_cluster_search",
                "kind": kind,
                "cluster_id": cluster_id,
                "rank": rank,
                "strength": "",
                "value": float(scores[kind][cluster_id]),
                "control": float(np.median(scores[kind][np.isfinite(scores[kind])])),
                "n": decoder_size,
            }
        )
    return rows, scores


def _label_means(hidden: np.ndarray, kinds: np.ndarray, labels: np.ndarray, kind: str, n: int) -> np.ndarray:
    return np.stack([hidden[(kinds == kind) & (labels == label)].mean(0) for label in range(n)])


def _single_token(tokenizer, word: str) -> int:
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is not a single GPT-2 token")
    return int(ids[0])


def _patch_once(model, tokenizer, prompt, source_word, original_word, counterfactual_word, delta, rng):
    import torch
    tokens = tokenizer(prompt, return_tensors="pt")
    source_ids = tokenizer.encode(" " + source_word, add_special_tokens=False)
    ids = tokens["input_ids"][0].tolist()
    position = next(i for i in range(len(ids) - len(source_ids) + 1) if ids[i : i + len(source_ids)] == source_ids)
    original_id = _single_token(tokenizer, original_word)
    cf_id = _single_token(tokenizer, counterfactual_word)
    delta_t = torch.tensor(delta, dtype=torch.float32)
    random = torch.tensor(rng.normal(size=delta.shape), dtype=torch.float32)
    random = random / random.norm().clamp_min(1e-12) * delta_t.norm()

    def logits_with(step):
        def hook(_module, args):
            hidden = args[0].clone()
            hidden[:, position] += step
            return (hidden, *args[1:])
        handle = model.transformer.h[7].register_forward_pre_hook(hook)
        try:
            with torch.no_grad():
                return model(**tokens).logits[0, -1].detach()
        finally:
            handle.remove()

    with torch.no_grad():
        base = model(**tokens).logits[0, -1].detach()
    sem, ctl = logits_with(delta_t), logits_with(random)
    base_gap = float(base[cf_id] - base[original_id])
    return {
        "semantic_delta": float(sem[cf_id] - sem[original_id]) - base_gap,
        "random_delta": float(ctl[cf_id] - ctl[original_id]) - base_gap,
    }


def _plot(rows, path: Path) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    search = [r for r in rows if r["test"] == "sae_cluster_search"]
    axes[0].bar([r["kind"] for r in search], [1001 - int(r["rank"]) for r in search], color=[BLUE, TEAL])
    axes[0].set_ylabel("reverse rank (1000 = best)")
    axes[0].set_title("Search over 1,000 SAE clusters")
    style_axes(axes[0])
    patch = [r for r in rows if r["test"] == "causal_patch"]
    kinds = ("weekdays", "months")
    x = np.arange(2)
    best_rows = []
    best_labels = []
    for kind in kinds:
        kind_rows = [r for r in patch if r["kind"] == kind]
        strengths = sorted({float(r["strength"]) for r in kind_rows})
        best = max(
            strengths,
            key=lambda strength: np.mean([
                r["value"] - r["control"]
                for r in kind_rows
                if float(r["strength"]) == strength
            ]),
        )
        best_rows.append([r for r in kind_rows if float(r["strength"]) == best])
        best_labels.append(f"{kind}\n(best strength {best:g})")
    axes[1].bar(x - .18, [np.mean([r["value"] for r in sub]) for sub in best_rows], .36, color=ACCENT, label="SAE subspace")
    axes[1].bar(x + .18, [np.mean([r["control"] for r in sub]) for sub in best_rows], .36, color=MUTED, label="same-norm random")
    axes[1].set_xticks(x, best_labels)
    axes[1].set_ylabel("counterfactual logit-gap change")
    axes[1].set_title("Layer-7 calendar-token patch")
    legend = axes[1].legend(fontsize=8)
    style_axes(axes[1])
    style_legend(legend)
    fig.suptitle("Not All Features Are Linear: SAE search + causal patch", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
