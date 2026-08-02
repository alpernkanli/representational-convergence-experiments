"""µ3 reduced reproduction: task-conditioned circular calendar features.

Engels et al. (2024) fit two-dimensional circular probes to hidden states at
the weekday/month token in natural modular-arithmetic prompts. This script
reproduces that measurement on Qwen3.5-4B:

* the paper's full weekday (7x7) and month (12x12) prompt grids;
* hidden states at the calendar-token position for every layer;
* duration-held-out circular probes, so the result must generalize across
  task contexts;
* shuffled-label and rank-1 controls.

The paper's activation-patching experiment is outside this reduced run. This
is nevertheless a direct reproduction of its circular-probe method, rather
than a PCA illustration over seven or twelve bare tokens.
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
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repconvlab.model_registry import resolve_model_id
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, set_lab_style, style_axes, style_legend
from repconvlab.provenance import write_artifact_metadata


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen35-4b")
    parser.add_argument(
        "--cache",
        default="outputs/embeddings/qwen35_4b_calendar_token_layers.npz",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-extract-missing", action="store_true")
    parser.add_argument("--output-dir", default="outputs/multidimensional_calendar")
    args = parser.parse_args()

    cache = Path(args.cache)
    if not cache.exists() and not args.no_extract_missing:
        _extract(
            model_alias=args.model,
            cache=cache,
            batch_size=args.batch_size,
            requested_device=args.device,
            requested_dtype=args.dtype,
        )
    if not cache.exists():
        raise SystemExit(f"missing task-activation cache: {cache}")
    data = np.load(cache)
    activations = data["activations"].astype(np.float64)
    task_ids = data["task_ids"].astype(int)
    labels = data["labels"].astype(int)
    durations = data["durations"].astype(int)
    correct = data["correct"].astype(float)

    rows = []
    rng = np.random.default_rng(args.seed)
    for task_id, task_name in enumerate(("weekdays", "months")):
        mask = task_ids == task_id
        task_activations = activations[mask]
        task_labels = labels[mask]
        task_durations = durations[mask]
        for layer in range(task_activations.shape[1]):
            x = task_activations[:, layer, :]
            folds = _prepare_duration_folds(x, task_durations)
            score = _duration_heldout_circle_probe(
                x, task_labels, task_durations, folds=folds
            )
            null = np.empty(args.permutations)
            for permutation in range(args.permutations):
                shuffled = rng.permutation(task_labels)
                null[permutation] = _duration_heldout_circle_probe(
                    x,
                    shuffled,
                    task_durations,
                    score_labels=task_labels,
                    folds=folds,
                )["circle_r2"]
            rows.append(
                {
                    "task": task_name,
                    "layer": layer,
                    "circle_r2": score["circle_r2"],
                    "rank1_circle_r2": score["rank1_circle_r2"],
                    "phase_accuracy": score["phase_accuracy"],
                    "chance": 1.0 / len(np.unique(task_labels)),
                    "null_mean": float(null.mean()),
                    "null_95": float(np.quantile(null, 0.95)),
                    "z_vs_null": (
                        score["circle_r2"] - float(null.mean())
                    )
                    / max(float(null.std()), 1e-12),
                    "model_task_accuracy": float(correct[mask].mean()),
                    "n_prompts": int(mask.sum()),
                }
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "multidimensional_calendar.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    fig_path = output_dir / "multidimensional_calendar.png"
    _plot(rows, fig_path)
    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")
    for task in ("weekdays", "months"):
        subset = [row for row in rows if row["task"] == task]
        best = max(subset, key=lambda row: float(row["circle_r2"]) - float(row["null_95"]))
        print(
            f"{task:<8} model accuracy={best['model_task_accuracy']:.3f}; "
            f"best L{best['layer']} circle R2={best['circle_r2']:.3f}, "
            f"rank-1={best['rank1_circle_r2']:.3f}, null95={best['null_95']:.3f}, "
            f"phase accuracy={best['phase_accuracy']:.3f}"
        )


def _prompt_rows() -> list[dict[str, int | str]]:
    rows = []
    for task_id, (task, names, unit, lead) in enumerate(
        (
            (0, WEEKDAYS, "days", "Let's do some day of the week math."),
            (1, MONTHS, "months", "Let's do some calendar math."),
        )
    ):
        for label, name in enumerate(names):
            for duration in range(1, len(names) + 1):
                rows.append(
                    {
                        "task_id": task_id,
                        "label": label,
                        "duration": duration,
                        "alpha": name,
                        "answer": names[(label + duration) % len(names)],
                        "prompt": (
                            f"{lead} {NUMBER_WORDS[duration].capitalize()} "
                            f"{unit} from {name} is"
                        ),
                    }
                )
    return rows


def _extract(
    *,
    model_alias: str,
    cache: Path,
    batch_size: int,
    requested_device: str,
    requested_dtype: str,
) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("install the dependencies in requirements.txt") from exc

    device = _pick_device(torch, requested_device)
    dtype = _pick_dtype(torch, requested_dtype, device)
    model_id = resolve_model_id(model_alias)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    rows = _prompt_rows()
    activation_batches = []
    correct = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            print(
                f"calendar extraction: prompts {start + 1}-"
                f"{start + len(batch_rows)} / {len(rows)}",
                flush=True,
            )
            prompts = [str(row["prompt"]) for row in batch_rows]
            encoded = tokenizer(prompts, padding=True, return_tensors="pt")
            positions = [
                _subsequence_end(
                    encoded["input_ids"][index, : int(encoded["attention_mask"][index].sum())].tolist(),
                    tokenizer.encode(f" {row['alpha']}", add_special_tokens=False),
                )
                for index, row in enumerate(batch_rows)
            ]
            tokens = {key: value.to(device) for key, value in encoded.items()}
            output = model(**tokens, output_hidden_states=True)
            layers = torch.stack(
                [
                    torch.stack(
                        [hidden[index, position] for index, position in enumerate(positions)]
                    )
                    for hidden in output.hidden_states
                ],
                dim=1,
            )
            activation_batches.append(layers.cpu().float().numpy().astype(np.float16))

            last_positions = tokens["attention_mask"].sum(dim=1) - 1
            next_logits = output.logits[
                torch.arange(len(batch_rows), device=device), last_positions
            ]
            for index, row in enumerate(batch_rows):
                names = WEEKDAYS if int(row["task_id"]) == 0 else MONTHS
                tokenized_names = [
                    tokenizer.encode(f" {name}", add_special_tokens=False) for name in names
                ]
                if any(len(ids) != 1 for ids in tokenized_names):
                    raise ValueError(
                        "calendar answer scoring requires every candidate to be a "
                        f"single token; got {tokenized_names}"
                    )
                candidate_ids = [ids[0] for ids in tokenized_names]
                if len(set(candidate_ids)) != len(candidate_ids):
                    raise ValueError("calendar answer candidates do not have unique token ids")
                prediction = int(next_logits[index, candidate_ids].argmax().item())
                expected = (int(row["label"]) + int(row["duration"])) % len(names)
                correct.append(int(prediction == expected))

    matrix = np.concatenate(activation_batches, axis=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        activations=matrix,
        task_ids=np.array([row["task_id"] for row in rows], dtype=np.int16),
        labels=np.array([row["label"] for row in rows], dtype=np.int16),
        durations=np.array([row["duration"] for row in rows], dtype=np.int16),
        correct=np.array(correct, dtype=np.int8),
    )
    sidecar = write_artifact_metadata(
        cache,
        kind="task_conditioned_calendar_activations",
        parameters={
            "model_alias": model_alias,
            "model_id": model_id,
            "model_revision": getattr(model.config, "_commit_hash", None),
            "prompt_templates": [
                "Let's do some day of the week math. {duration} days from {weekday} is",
                "Let's do some calendar math. {duration} months from {month} is",
            ],
            "position": "final token of alpha weekday/month",
            "shape": list(matrix.shape),
            "dtype": str(dtype).replace("torch.", ""),
            "device": device,
        },
    )
    print(f"Wrote {cache} with shape {matrix.shape}")
    print(f"Wrote provenance {sidecar}")
    del model
    if device == "mps":
        torch.mps.empty_cache()


def _subsequence_end(sequence: list[int], pattern: list[int]) -> int:
    if not pattern:
        raise ValueError("empty token pattern")
    matches = [
        start + len(pattern) - 1
        for start in range(len(sequence) - len(pattern) + 1)
        if sequence[start : start + len(pattern)] == pattern
    ]
    if not matches:
        raise ValueError(f"token pattern {pattern} not found in prompt ids")
    return matches[-1]


def _duration_heldout_circle_probe(
    x: np.ndarray,
    labels: np.ndarray,
    durations: np.ndarray,
    *,
    score_labels: np.ndarray | None = None,
    pca_dim: int = 5,
    ridge: float = 1e-3,
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    | None = None,
) -> dict[str, float]:
    """Fit on all-but-one durations and score the held-out task contexts."""

    target_labels = labels if score_labels is None else score_labels
    classes = int(target_labels.max()) + 1
    target = np.column_stack(
        [
            np.cos(2 * np.pi * labels / classes),
            np.sin(2 * np.pi * labels / classes),
        ]
    )
    scored_target = np.column_stack(
        [
            np.cos(2 * np.pi * target_labels / classes),
            np.sin(2 * np.pi * target_labels / classes),
        ]
    )
    predictions = np.zeros_like(target, dtype=np.float64)
    rank1_predictions = np.zeros_like(target, dtype=np.float64)
    prepared = folds or _prepare_duration_folds(
        x, durations, pca_dim=pca_dim, ridge=ridge
    )
    for train, test, train_x, test_x, reg in prepared:
        weights = np.linalg.solve(train_x.T @ train_x + reg, train_x.T @ target[train])
        predictions[test] = test_x @ weights
        u, singular, vt_w = np.linalg.svd(weights[:-1], full_matrices=False)
        rank1_weights = np.zeros_like(weights)
        rank1_weights[:-1] = singular[0] * np.outer(u[:, 0], vt_w[0])
        rank1_weights[-1] = weights[-1]
        rank1_predictions[test] = test_x @ rank1_weights

    denominator = float(np.sum((scored_target - scored_target.mean(axis=0)) ** 2))
    circle_r2 = 1.0 - float(np.sum((scored_target - predictions) ** 2)) / denominator
    rank1_r2 = 1.0 - float(np.sum((scored_target - rank1_predictions) ** 2)) / denominator
    angles = np.mod(np.arctan2(predictions[:, 1], predictions[:, 0]), 2 * np.pi)
    predicted_labels = np.rint(angles * classes / (2 * np.pi)).astype(int) % classes
    return {
        "circle_r2": circle_r2,
        "rank1_circle_r2": rank1_r2,
        "phase_accuracy": float(np.mean(predicted_labels == target_labels)),
    }


def _prepare_duration_folds(
    x: np.ndarray,
    durations: np.ndarray,
    *,
    pca_dim: int = 5,
    ridge: float = 1e-3,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Cache label-independent PCA fold designs for real and shuffled probes."""

    folds = []
    for duration in np.unique(durations):
        train = durations != duration
        test = ~train
        mean = x[train].mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(x[train] - mean, full_matrices=False)
        basis = vt[: min(pca_dim, vt.shape[0])].T
        train_x = (x[train] - mean) @ basis
        test_x = (x[test] - mean) @ basis
        train_x = np.column_stack([train_x, np.ones(train_x.shape[0])])
        test_x = np.column_stack([test_x, np.ones(test_x.shape[0])])
        reg = ridge * np.eye(train_x.shape[1])
        reg[-1, -1] = 0
        folds.append((train, test, train_x, test_x, reg))
    return folds


def _pick_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _pick_dtype(torch, requested: str, device: str):
    if requested == "fp32":
        return torch.float32
    if requested == "fp16":
        return torch.float16
    if requested == "bf16":
        return torch.bfloat16
    return torch.float16 if device in {"mps", "cuda"} else torch.float32


def _plot(rows: list[dict[str, float | int | str]], path: Path) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, task, color in zip(axes, ("weekdays", "months"), (BLUE, ACCENT)):
        subset = [row for row in rows if row["task"] == task]
        layers = [int(row["layer"]) for row in subset]
        ax.plot(
            layers,
            [float(row["circle_r2"]) for row in subset],
            "o-",
            ms=3,
            color=color,
            label="2-D circular probe",
        )
        ax.plot(
            layers,
            [float(row["rank1_circle_r2"]) for row in subset],
            "--",
            color=MUTED,
            label="rank-1 control",
        )
        ax.plot(
            layers,
            [float(row["null_95"]) for row in subset],
            ":",
            color=INK,
            label="shuffled-label 95%",
        )
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlabel("layer")
        ax.set_title(task)
        style_axes(ax)
    axes[0].set_ylabel("duration-held-out circle R2")
    handles, labels = axes[1].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=3,
        fontsize=8,
    )
    style_legend(legend)
    fig.suptitle(
        "Not All Features Are 1-D reduced reproduction: task-conditioned circular probes",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
