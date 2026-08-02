"""M1 depth reproduction: alignment against measured language capability.

The reduced M1 artifact used parameter count.  This appendix replaces that
proxy with the paper's language-model capability quantity, ``1 - bits/byte``,
on a fixed local held-out prose corpus.  It uses four causal checkpoints over
the same C1 prompts and reports raw and permutation-calibrated mutual-kNN.

The corpus is intentionally local and small (vendored paper documentation),
not the paper's four-million-token OpenWebText evaluation.  The important
upgrade is methodological: capability is now measured from predictions and
is independent of representation width.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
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
from repconvlab.preprocess import prepare_features


MODELS = (
    ("gpt2", "openai-community/gpt2", "GPT-2", "outputs/embeddings/gpt2_c1_layers.npy"),
    ("pythia-410m", "EleutherAI/pythia-410m", "Pythia", "outputs/embeddings/pythia_410m_c1_layers.npy"),
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2", "outputs/embeddings/smollm2_360m_c1_layers.npy"),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5", "outputs/embeddings/qwen25_1_5b_c1_layers.npy"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bytes", type=int, default=6_000)
    parser.add_argument("--chunk-tokens", type=int, default=256)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/prh_benchmark_curve")
    args = parser.parse_args()

    missing = [path for *_, path in MODELS if not (ROOT / path).exists()]
    if missing:
        raise SystemExit("missing shared-prompt caches:\n  " + "\n  ".join(missing))
    corpus = _corpus(args.max_bytes)
    capabilities = {}
    for name, model_id, family, _ in MODELS:
        bpb, tokens, bytes_ = _bits_per_byte(model_id, corpus, args.chunk_tokens)
        capabilities[name] = {"bits_per_byte": bpb, "capability": 1.0 - bpb, "tokens": tokens, "bytes": bytes_, "family": family}
        print(f"{name:<14} bits/byte={bpb:.4f} capability={1-bpb:+.4f} ({tokens} tokens)")

    arrays = {
        name: prepare_features(np.load(ROOT / path)[:, -1].astype(np.float64))
        for name, _, _, path in MODELS
    }
    rng = np.random.default_rng(args.seed)
    rows = []
    for left, right in itertools.combinations([row[0] for row in MODELS], 2):
        raw = _mutual_knn(arrays[left], arrays[right], k=10)
        null = np.array([
            _mutual_knn(arrays[left], arrays[right][rng.permutation(arrays[right].shape[0])], k=10)
            for _ in range(args.permutations)
        ])
        threshold = float(np.quantile(null, 0.95))
        rows.append(
            {
                "left": left,
                "right": right,
                "same_family": int(capabilities[left]["family"] == capabilities[right]["family"]),
                "left_bits_per_byte": capabilities[left]["bits_per_byte"],
                "right_bits_per_byte": capabilities[right]["bits_per_byte"],
                "pair_capability": (capabilities[left]["capability"] + capabilities[right]["capability"]) / 2,
                "raw_mutual_knn": raw,
                "null_threshold_95": threshold,
                "calibrated_mutual_knn": raw if raw > threshold else 0.0,
                "p_value": float((1 + np.sum(null >= raw)) / (args.permutations + 1)),
                "permutations": args.permutations,
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "prh_benchmark_curve.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output_dir / "prh_benchmark_curve.png")
    print(f"Wrote {csv_path}")
    print(f"Spearman rho capability/alignment: raw={_rho(rows, 'raw_mutual_knn'):+.3f}, calibrated={_rho(rows, 'calibrated_mutual_knn'):+.3f}")


def _corpus(max_bytes: int) -> str:
    """Held-out prose for the bits/byte measurement.

    Read from two fetched source trees rather than shipped, because this
    repository hosts no upstream material.  Both are pinned GitHub archives with
    a recorded checksum, so every checkout that fetches them measures capability
    on identical bytes.
    """
    paths = (
        ROOT / "papers/MultiDimensionalFeatures-main/README.md",
        ROOT / "papers/Aristotelian-main/README.md",
    )
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise SystemExit(
            f"missing corpus source: {missing[0].relative_to(ROOT)}\n"
            "This lab hosts no upstream material.\n"
            "Run: python3 scripts/fetch_papers.py --source"
        )
    text = "\n\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in paths)
    corpus = text.encode("utf-8")[:max_bytes]
    if len(corpus) < max_bytes:
        raise SystemExit(f"corpus is {len(corpus)} bytes, need {max_bytes}")
    return corpus.decode("utf-8", errors="ignore")


def _bits_per_byte(model_id: str, text: str, chunk_tokens: int) -> tuple[float, int, int]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require_cached(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.float32,
    ).eval()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    nll = 0.0
    predicted = 0
    with torch.no_grad():
        for start in range(0, max(ids.numel() - 1, 0), chunk_tokens):
            chunk = ids[start : start + chunk_tokens + 1]
            if chunk.numel() < 2:
                continue
            output = model(input_ids=chunk[None], labels=chunk[None])
            count = chunk.numel() - 1
            nll += float(output.loss) * count
            predicted += count
    del model
    byte_count = len(text.encode("utf-8"))
    return nll / (math.log(2) * max(byte_count, 1)), predicted, byte_count


def _mutual_knn(a: np.ndarray, b: np.ndarray, *, k: int) -> float:
    def neighbours(x):
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        return np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]

    ia, ib = neighbours(a), neighbours(b)
    return float(np.mean([np.intersect1d(x, y).size / k for x, y in zip(ia, ib)]))


def _ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values))
    return ranks


def _rho(rows, key: str) -> float:
    return float(np.corrcoef(_ranks([float(r["pair_capability"]) for r in rows]), _ranks([float(r[key]) for r in rows]))[0, 1])


def _plot(rows, path: Path) -> None:
    set_lab_style()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    same = np.array([bool(r["same_family"]) for r in rows])
    x = np.array([r["pair_capability"] for r in rows])
    raw = np.array([r["raw_mutual_knn"] for r in rows])
    calibrated = np.array([r["calibrated_mutual_knn"] for r in rows])
    ax.scatter(x[~same], raw[~same], color=BLUE, marker="o", s=55, label="raw, cross-family")
    ax.scatter(x[~same], calibrated[~same], color=ACCENT, marker="s", s=45, label="calibrated, cross-family")
    ax.scatter(x[same], raw[same], facecolor="none", edgecolor=BLUE, marker="o", s=65, label="raw, same-family")
    ax.scatter(x[same], calibrated[same], facecolor="none", edgecolor=ACCENT, marker="s", s=55, label="calibrated, same-family")
    ax.set_xlabel("pair capability = mean(1 − bits/byte)")
    ax.set_ylabel("mutual-kNN@10")
    ax.set_title("PRH depth reproduction: measured capability, not parameter count", color=INK)
    legend = ax.legend(fontsize=8)
    style_axes(ax)
    style_legend(legend)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
