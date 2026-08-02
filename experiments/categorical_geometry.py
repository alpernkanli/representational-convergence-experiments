"""µ2 reduced reproduction: are categories polytopes and hierarchies orthogonal?

Park, Choe, Jiang & Veitch (2024), "The Geometry of Categorical and
Hierarchical Concepts in Large Language Models" (arXiv:2406.01506), extend
the linear representation hypothesis past single directions with two claims:

1. **Hierarchical orthogonality.** A child concept's vector, measured
   relative to its parent, is orthogonal to the parent's own direction.
   ("mammal - animal" should be ⊥ to "animal".)
2. **Categorical polytopes.** The members of a category sit as a simplex:
   after centering, member vectors are near-equidistant and near-equiangular
   rather than collinear.

Both are tested here on WordNet noun hierarchies against a model's
unembedding matrix, in the causal (covariance-whitened) inner product the
paper requires — the same whitening as `lrh_concept_directions.py`, since
these claims are only stated to hold under that geometry.

Controls, because "orthogonal in high dimensions" is nearly free:

- **random-direction control** — random vectors in the same space, same
  whitening, same test. This is the floor.
- **unrelated-pair control** — real concept vectors that are *not* in a
  parent-child relation. If hierarchy matters, related pairs should look
  different from these.
- **leave-one-child-out parent** — a child is never subtracted from a parent
  mean that contains that same child.
- **matched simplex controls** — equally sized random clouds and pooled real
  members establish whether a high participation ratio is distinctive.

Needs WordNet: `python3 -m pip install nltk` then
`python3 -c "import nltk; nltk.download('wordnet')"`.

Run:
    python3 experiments/categorical_geometry.py
    python3 experiments/categorical_geometry.py --model qwen35-9b --max-parents 40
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
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, set_lab_style, style_axes, style_legend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen35-4b")
    parser.add_argument("--max-parents", type=int, default=60)
    parser.add_argument("--min-members", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/categorical_geometry")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hierarchy = _wordnet_hierarchy(max_parents=args.max_parents, min_members=args.min_members)
    if not hierarchy:
        raise SystemExit("no usable WordNet hierarchies found")
    print(f"candidate parent categories from WordNet: {len(hierarchy)}")

    gamma, vocab = _load_unembeddings(args.model)
    whitener = _inverse_sqrt_covariance(gamma)
    print(f"unembedding matrix: {gamma.shape}")

    concepts = _concept_vectors(hierarchy, gamma, vocab, whitener, min_members=args.min_members)
    print(f"concepts with >= {args.min_members} single-token members: {len(concepts)}")

    ortho_rows = _hierarchy_test(hierarchy, concepts)
    rng = np.random.default_rng(args.seed)
    simplex_rows = _simplex_test(hierarchy, concepts)
    simplex_random, simplex_pooled = _simplex_controls(simplex_rows, concepts, rng=rng)
    control = _random_control(gamma.shape[1], whitener, n=len(ortho_rows) or 20, rng=rng)
    unrelated = _unrelated_control(concepts, n=len(ortho_rows) or 20, rng=rng)

    if not ortho_rows:
        raise SystemExit("no parent-child pairs survived tokenization; try --min-members 3")

    csv_path = output_dir / "categorical_geometry.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test", "parent", "child", "value"])
        for parent, child, value in ortho_rows:
            writer.writerow(["hierarchy_cos", parent, child, f"{value:.4f}"])
        for parent, value in simplex_rows:
            writer.writerow(["simplex_ratio", parent, "", f"{value:.4f}"])
        for value in simplex_random:
            writer.writerow(["simplex_random_control", "", "", f"{value:.4f}"])
        for value in simplex_pooled:
            writer.writerow(["simplex_pooled_control", "", "", f"{value:.4f}"])
        for value in control:
            writer.writerow(["random_control_cos", "", "", f"{value:.4f}"])
        for value in unrelated:
            writer.writerow(["unrelated_pair_cos", "", "", f"{value:.4f}"])

    fig_path = output_dir / "categorical_geometry.png"
    _plot(
        ortho_rows,
        control,
        unrelated,
        simplex_rows,
        simplex_random,
        simplex_pooled,
        args.model,
        fig_path,
    )

    hier = np.abs([v for _, _, v in ortho_rows])
    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    print()
    print("Test 1 — hierarchical orthogonality  |cos(child - parent, parent)|, lower = more orthogonal")
    print(f"  parent-child pairs   mean {hier.mean():.4f}   median {np.median(hier):.4f}   n={len(hier)}")
    print(f"  unrelated pairs      mean {np.abs(unrelated).mean():.4f}   (real vectors, no hierarchy)")
    print(f"  random control       mean {np.abs(control).mean():.4f}   (floor)")
    print()
    ratios = np.array([v for _, v in simplex_rows])
    print("Test 2 — simplex structure  (member spread ratio, 1.0 = perfect simplex, 0 = collinear)")
    print(f"  categories           mean {ratios.mean():.4f}   median {np.median(ratios):.4f}   n={len(ratios)}")
    print(f"  random clouds        mean {simplex_random.mean():.4f}")
    print(f"  pooled real members  mean {simplex_pooled.mean():.4f}")


def _wordnet_hierarchy(*, max_parents: int, min_members: int) -> dict[str, dict[str, list[str]]]:
    """Parent category -> {child category -> member lemmas}, from WordNet nouns."""
    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise SystemExit(
            "This experiment needs WordNet: python3 -m pip install nltk"
        ) from exc

    try:
        wn.all_synsets  # noqa: B018 - touch the lazy loader
        next(iter(wn.all_synsets("n")))
    except LookupError:
        # macOS framework Python often ships without usable root certs, which
        # makes nltk.download fail with CERTIFICATE_VERIFY_FAILED; point it at
        # certifi's bundle before retrying.
        print("WordNet corpus not found; downloading...")
        import ssl

        import certifi

        ssl._create_default_https_context = lambda *a, **k: ssl.create_default_context(
            cafile=certifi.where()
        )
        if not nltk.download("wordnet"):
            raise SystemExit(
                'WordNet download failed. Try: python3 -c "import nltk; nltk.download(\'wordnet\')"'
            )

    hierarchy: dict[str, dict[str, list[str]]] = {}
    for synset in wn.all_synsets("n"):
        children = synset.hyponyms()
        if len(children) < 2:
            continue
        entry: dict[str, list[str]] = {}
        for child in children:
            lemmas = [lemma.name().replace("_", " ") for lemma in child.lemmas()]
            members = [w for w in lemmas if " " not in w]
            grand = [
                lemma.name().replace("_", " ")
                for g in child.hyponyms()
                for lemma in g.lemmas()
            ]
            members += [w for w in grand if " " not in w]
            if len(set(members)) >= min_members:
                entry[child.name().split(".")[0]] = sorted(set(members))
        if len(entry) >= 2:
            hierarchy[synset.name().split(".")[0]] = entry
        if len(hierarchy) >= max_parents:
            break
    return hierarchy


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
    weight = model.get_output_embeddings().weight.detach().float().cpu().numpy().astype(np.float64)
    vocab = tokenizer.get_vocab()
    del model
    return weight, vocab


def _inverse_sqrt_covariance(gamma: np.ndarray) -> np.ndarray:
    centered = gamma - gamma.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / centered.shape[0]
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, 1e-10, None)
    return eigvecs @ np.diag(eigvals**-0.5) @ eigvecs.T


def _single_token_id(word: str, vocab: dict[str, int]) -> int | None:
    for candidate in (f"Ġ{word.strip()}", word.strip()):
        token_id = vocab.get(candidate)
        if token_id is not None:
            return token_id
    return None


def _concept_vectors(
    hierarchy: dict[str, dict[str, list[str]]],
    gamma: np.ndarray,
    vocab: dict[str, int],
    whitener: np.ndarray,
    *,
    min_members: int,
) -> dict[str, np.ndarray]:
    """Whitened mean unembedding per concept, plus per-concept member matrices."""
    concepts: dict[str, np.ndarray] = {}
    for parent, children in hierarchy.items():
        all_members: list[str] = []
        for child, members in children.items():
            ids = [i for i in (_single_token_id(w, vocab) for w in members) if i is not None]
            if len(ids) >= min_members:
                vecs = gamma[ids] @ whitener
                concepts[f"{parent}/{child}"] = vecs.mean(axis=0)
                concepts.setdefault(f"__members__{parent}/{child}", vecs)
                all_members.extend(members)
        ids = [
            i
            for i in (_single_token_id(w, vocab) for w in sorted(set(all_members)))
            if i is not None
        ]
        if len(ids) >= min_members:
            concepts[parent] = (gamma[ids] @ whitener).mean(axis=0)
    return concepts


def _hierarchy_test(
    hierarchy: dict[str, dict[str, list[str]]], concepts: dict[str, np.ndarray]
) -> list[tuple[str, str, float]]:
    """cos(child - leave-one-child-out parent, parent): predicted near 0."""
    rows = []
    for parent, children in hierarchy.items():
        for child in children:
            key = f"{parent}/{child}"
            if key not in concepts:
                continue
            sibling_members = [
                concepts[f"__members__{parent}/{other}"]
                for other in children
                if other != child and f"__members__{parent}/{other}" in concepts
            ]
            if not sibling_members:
                continue
            p = np.concatenate(sibling_members, axis=0).mean(axis=0)
            delta = concepts[key] - p
            rows.append((parent, child, _cos(delta, p)))
    return rows


def _spread_ratio(vecs: np.ndarray) -> float:
    """Normalized participation ratio of a centered point cloud."""

    centered = vecs - vecs.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular**2
    if power.sum() <= 0:
        return 0.0
    participation = (power.sum() ** 2) / (power**2).sum()
    return float(participation / (vecs.shape[0] - 1))


def _simplex_test(
    hierarchy: dict[str, dict[str, list[str]]], concepts: dict[str, np.ndarray]
) -> list[tuple[str, float]]:
    """Spread ratio of category members: 1.0 = simplex-like, 0 = collinear.

    Uses the participation ratio of the member scatter's eigenvalues,
    normalized by the number of members: a k-member simplex spans k-1
    dimensions roughly evenly, a collinear set spans one.
    """
    rows = []
    for parent, children in hierarchy.items():
        for child in children:
            vecs = concepts.get(f"__members__{parent}/{child}")
            if vecs is None or vecs.shape[0] < 3:
                continue
            rows.append((f"{parent}/{child}", _spread_ratio(vecs)))
    return rows


def _simplex_controls(
    simplex_rows: list[tuple[str, float]],
    concepts: dict[str, np.ndarray],
    *,
    rng,
) -> tuple[np.ndarray, np.ndarray]:
    """Size-matched isotropic and pooled-real baselines for simplex scores."""

    member_sets = {
        key.removeprefix("__members__"): value
        for key, value in concepts.items()
        if key.startswith("__members__")
    }
    if not member_sets:
        return np.zeros(0), np.zeros(0)
    pool = np.concatenate(list(member_sets.values()), axis=0)
    random_scores = []
    pooled_scores = []
    for name, _ in simplex_rows:
        vecs = member_sets[name]
        random_scores.append(_spread_ratio(rng.normal(size=vecs.shape)))
        replace = pool.shape[0] < vecs.shape[0]
        idx = rng.choice(pool.shape[0], size=vecs.shape[0], replace=replace)
        pooled_scores.append(_spread_ratio(pool[idx]))
    return np.asarray(random_scores), np.asarray(pooled_scores)


def _random_control(dim: int, whitener: np.ndarray, *, n: int, rng) -> np.ndarray:
    values = []
    for _ in range(n):
        a = rng.normal(size=dim) @ whitener
        b = rng.normal(size=dim) @ whitener
        values.append(_cos(b - a, a))
    return np.array(values)


def _unrelated_control(concepts: dict[str, np.ndarray], *, n: int, rng) -> np.ndarray:
    keys = [k for k in concepts if not k.startswith("__members__") and "/" not in k]
    if len(keys) < 2:
        return np.zeros(0)
    values = []
    for _ in range(n):
        a_key, b_key = rng.choice(keys, size=2, replace=False)
        a, b = concepts[a_key], concepts[b_key]
        values.append(_cos(b - a, a))
    return np.array(values)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 0:
        return 0.0
    return float(a @ b / denom)


def _plot(
    ortho_rows: list[tuple[str, str, float]],
    control: np.ndarray,
    unrelated: np.ndarray,
    simplex_rows: list[tuple[str, float]],
    simplex_random: np.ndarray,
    simplex_pooled: np.ndarray,
    model: str,
    path: Path,
) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    hier = np.abs([v for _, _, v in ortho_rows])
    bins = np.linspace(0, max(0.6, float(hier.max())), 26)
    axes[0].hist(hier, bins=bins, color=BLUE, alpha=0.85, label=f"parent-child (n={len(hier)})")
    if unrelated.size:
        axes[0].hist(np.abs(unrelated), bins=bins, color=ACCENT, alpha=0.55, label="unrelated pairs")
    axes[0].hist(np.abs(control), bins=bins, color=MUTED, alpha=0.5, label="random control")
    axes[0].axvline(float(hier.mean()), color=BLUE, ls="--", lw=1.2)
    axes[0].set_xlabel("|cos(child − parent, parent)|   (0 = orthogonal)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Test 1 — hierarchical orthogonality", fontsize=11)
    legend = axes[0].legend(fontsize=8)
    style_axes(axes[0])
    style_legend(legend)

    ratios = np.array([v for _, v in simplex_rows])
    bins2 = np.linspace(0.0, 1.0, 25)
    axes[1].hist(ratios, bins=bins2, color=TEAL, alpha=0.75, label="categories")
    axes[1].hist(
        simplex_random,
        bins=bins2,
        color=MUTED,
        alpha=0.4,
        label="random clouds",
    )
    axes[1].hist(
        simplex_pooled,
        bins=bins2,
        color=ACCENT,
        alpha=0.35,
        label="pooled real members",
    )
    axes[1].axvline(float(ratios.mean()), color=TEAL, ls="--", lw=1.2)
    axes[1].set_xlabel("member spread ratio   (1 = simplex-like, 0 = collinear)")
    axes[1].set_ylabel("count")
    axes[1].set_title(f"Test 2 — category polytopes (n={len(ratios)})", fontsize=11)
    legend2 = axes[1].legend(fontsize=8)
    style_axes(axes[1])
    style_legend(legend2)

    fig.suptitle(
        f"Categorical & hierarchical geometry on {model} (causal inner product)",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
