"""µ4/µ5 depth reproduction: causal Fourier/base-10 activation patching.

Two controlled interventions run on cached Qwen2.5-1.5B:

* **Clock patch (µ4):** edit an operand along the learned period-2/5/10/100
  Fourier subspace and test whether addition logits move toward the
  counterfactual sum.
* **Arithmetic-in-the-Wild patch (µ5):** edit the offset token in weekday and
  month arithmetic using competing base-10 and semantic-cycle subspaces.

The µ5 paper's exact gated Llama-3.1-8B model is unavailable on this machine;
the CSV records that boundary explicitly.  These are causal transfer tests on
an open substitute, not an exact-model claim.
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

from repconvlab.model_registry import require_cached
from repconvlab.plot_style import ACCENT, BLUE, INK, MUTED, TEAL, set_lab_style, style_axes, style_legend


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen25-1.5b")
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/clock_arithmetic_patching")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = require_cached(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32).eval()
    blocks = model.model.layers
    if not 0 <= args.layer < len(blocks):
        raise SystemExit(f"layer must be in [0,{len(blocks)-1}]")
    rng = np.random.default_rng(args.seed)
    rows = []

    # µ4: learn number-coordinate -> residual map, then rotate/translate one
    # operand and ask the remaining network for the corresponding shifted sum.
    numbers = np.arange(0, 101)
    prompts = [f"The integer is {n}" for n in numbers]
    number_hidden = _hidden_at(model, tokenizer, prompts, [str(n) for n in numbers], args.layer)
    full_basis = _number_basis(numbers, include_linear=True, periods=(2, 5, 10, 100))
    clock_basis = _number_basis(numbers, include_linear=False, periods=(2, 5, 10, 100))
    full_coef = np.linalg.lstsq(full_basis, number_hidden, rcond=None)[0]
    clock_coef = np.linalg.lstsq(clock_basis, number_hidden, rcond=None)[0]
    candidates = [
        (a, b, shift)
        for a in range(1, 9)
        for b in range(1, 5)
        for shift in (1, 2)
        if a + b + shift <= 9
    ][: args.examples]
    for a, b, shift in candidates:
        prompt = f"{a} + {b} ="
        original, counterfactual = str(a + b), str(a + b + shift)
        for label, basis, coef in (("helix", full_basis, full_coef), ("clock_only", clock_basis, clock_coef)):
            delta = (_basis_row(a + shift, label) - _basis_row(a, label)) @ coef
            semantic, control = _patch_logit_movement(
                model, tokenizer, blocks, args.layer, prompt, str(a), original, counterfactual, delta, rng
            )
            rows.append(_row("mu4_clock", label, "integers", args.layer, semantic, control, exact=0))

    # µ5: learn the offset-token geometry in the task itself, then patch N to
    # N+1 and test whether the calendar answer moves accordingly.
    offsets = np.arange(36)
    for task, words, noun in (("weekdays", WEEKDAYS, "days"), ("months", MONTHS, "months")):
        prompts = [f"{n} {noun} after {words[0]} is" for n in offsets]
        hidden = _hidden_at(model, tokenizer, prompts, [str(n) for n in offsets], args.layer)
        base10 = _number_basis(offsets, include_linear=False, periods=(2, 5, 10))
        semantic_basis = _number_basis(offsets, include_linear=False, periods=(len(words), len(words) / 2, len(words) / 3))
        base10_coef = np.linalg.lstsq(base10, hidden, rcond=None)[0]
        semantic_coef = np.linalg.lstsq(semantic_basis, hidden, rcond=None)[0]
        for n in range(args.examples):
            original = words[n % len(words)]
            counterfactual = words[(n + 1) % len(words)]
            prompt = f"{n} {noun} after {words[0]} is"
            for label, basis, coef in (("base10", base10, base10_coef), ("semantic", semantic_basis, semantic_coef)):
                delta = (basis[n + 1] - basis[n]) @ coef
                moved, control = _patch_logit_movement(
                    model, tokenizer, blocks, args.layer, prompt, str(n), original, counterfactual, delta, rng
                )
                rows.append(_row("mu5_arithmetic", label, task, args.layer, moved, control, exact=0))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "clock_arithmetic_patching.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, output_dir / "clock_arithmetic_patching.png")
    print(f"Wrote {csv_path}")
    for test in ("mu4_clock", "mu5_arithmetic"):
        for intervention in sorted({r["intervention"] for r in rows if r["test"] == test}):
            sub = [r for r in rows if r["test"] == test and r["intervention"] == intervention]
            print(f"{test} {intervention:<10}: patch={np.mean([r['value'] for r in sub]):+.3f}, random={np.mean([r['control'] for r in sub]):+.3f}")


def _row(test, intervention, task, layer, value, control, exact):
    return {
        "test": test,
        "intervention": intervention,
        "task": task,
        "layer": layer,
        "value": value,
        "control": control,
        "excess": value - control,
        "exact_paper_model": exact,
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
    }


def _number_basis(values, *, include_linear: bool, periods) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    cols = []
    if include_linear:
        cols.append((values - 50.0) / 50.0)
    for period in periods:
        angle = 2 * np.pi * values / period
        cols.extend((np.cos(angle), np.sin(angle)))
    return np.stack(cols, axis=1)


def _basis_row(value: int, label: str) -> np.ndarray:
    if label == "helix":
        return _number_basis([value], include_linear=True, periods=(2, 5, 10, 100))[0]
    return _number_basis([value], include_linear=False, periods=(2, 5, 10, 100))[0]


def _hidden_at(model, tokenizer, prompts, substrings, layer, batch_size: int = 16):
    import torch
    rows = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            prompt_batch = prompts[start : start + batch_size]
            substring_batch = substrings[start : start + batch_size]
            tokens = tokenizer(prompt_batch, return_tensors="pt", padding=True)
            positions = [
                _find_subtokens(tokenizer, ids, substring)
                for ids, substring in zip(tokens["input_ids"].tolist(), substring_batch)
            ]
            out = model(**tokens, output_hidden_states=True)
            rows.extend(
                out.hidden_states[layer][index, position].detach().float().numpy()
                for index, position in enumerate(positions)
            )
    return np.stack(rows)


def _find_subtokens(tokenizer, ids, text: str) -> int:
    candidates = (tokenizer.encode(text, add_special_tokens=False), tokenizer.encode(" " + text, add_special_tokens=False))
    for sub in candidates:
        for index in range(len(ids) - len(sub) + 1):
            if ids[index : index + len(sub)] == sub:
                return index + len(sub) - 1
    raise ValueError(f"could not find tokenized {text!r}")


def _answer_id(tokenizer, word: str) -> int:
    for text in (" " + word, word):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(f"answer {word!r} is not a single token")


def _patch_logit_movement(model, tokenizer, blocks, layer, prompt, patch_text, original, counterfactual, delta, rng):
    import torch
    tokens = tokenizer(prompt, return_tensors="pt")
    position = _find_subtokens(tokenizer, tokens["input_ids"][0].tolist(), patch_text)
    original_id, cf_id = _answer_id(tokenizer, original), _answer_id(tokenizer, counterfactual)
    step = torch.tensor(delta, dtype=torch.float32)
    random = torch.tensor(rng.normal(size=delta.shape), dtype=torch.float32)
    random = random / random.norm().clamp_min(1e-12) * step.norm()

    def run(edit=None):
        handle = None
        if edit is not None:
            def hook(_module, args):
                hidden = args[0].clone()
                hidden[:, position] += edit
                return (hidden, *args[1:])
            handle = blocks[layer].register_forward_pre_hook(hook)
        try:
            with torch.no_grad():
                return model(**tokens).logits[0, -1].detach()
        finally:
            if handle is not None:
                handle.remove()
    base, patched, controlled = run(), run(step), run(random)
    base_gap = float(base[cf_id] - base[original_id])
    return float(patched[cf_id] - patched[original_id]) - base_gap, float(controlled[cf_id] - controlled[original_id]) - base_gap


def _plot(rows, path: Path) -> None:
    set_lab_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, test, title in zip(axes, ("mu4_clock", "mu5_arithmetic"), ("Clock-algorithm patch", "Base-10 calendar patch")):
        interventions = sorted({r["intervention"] for r in rows if r["test"] == test})
        x = np.arange(len(interventions))
        values = [np.mean([r["value"] for r in rows if r["test"] == test and r["intervention"] == name]) for name in interventions]
        controls = [np.mean([r["control"] for r in rows if r["test"] == test and r["intervention"] == name]) for name in interventions]
        ax.bar(x - .18, values, .36, color=ACCENT if test == "mu4_clock" else TEAL, label="structured patch")
        ax.bar(x + .18, controls, .36, color=MUTED, label="same-norm random")
        ax.set_xticks(x, interventions)
        ax.set_ylabel("counterfactual logit-gap change")
        ax.set_title(title)
        style_axes(ax)
    legend = axes[-1].legend(fontsize=8)
    style_legend(legend)
    fig.suptitle("Causal periodicity tests on an open dense model", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
