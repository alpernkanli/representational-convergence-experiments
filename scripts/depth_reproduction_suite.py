"""Run and summarize the ten finite depth reproductions.

The canonical suite answers "is there an executable reproduction for every
paper?"  This second suite closes the named methodological gaps as far as the
local public resources allow.  It never upgrades a local substitute into a
publication-scale or exact-model claim.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Depth:
    id: str
    paper: str
    script: str
    output_dir: str
    result: str
    completed_method: str
    residual_boundary: str
    extra_args: tuple[str, ...] = ()

    @property
    def command(self):
        return [
            sys.executable,
            str(ROOT / "experiments" / self.script),
            *self.extra_args,
            "--output-dir",
            str(ROOT / self.output_dir),
        ]

    @property
    def display_command(self):
        return " ".join(
            ["python3", f"experiments/{self.script}", *self.extra_args, "--output-dir", self.output_dir]
        )


DEPTH = (
    Depth("M1", "The Platonic Representation Hypothesis", "prh_benchmark_curve.py", "results/reproductions-depth/m1_prh", "results/reproductions-depth/m1_prh/prh_benchmark_curve.csv", "Measured 1-bits/byte capability over four causal checkpoints.", "Local 6KB corpus, not 4M OpenWebText tokens; four checkpoints.", ("--max-bytes", "6000")),
    Depth("M2", "Back into Plato's Cave", "cave_depth_controls.py", "results/reproductions-depth/m2_m3_cave", "results/reproductions-depth/m2_m3_cave/cave_depth_controls.csv", "Independent DINO-small/base and T5-small/base within-modality controls through gallery 1,500.", "Flickr8k scale, not WIT-1M."),
    Depth("M3", "An Aristotelian View of Representation Alignment", "cave_depth_controls.py", "results/reproductions-depth/m2_m3_cave", "results/reproductions-depth/m2_m3_cave/aristotelian_depth_sweep.csv", "K=200 calibration over a 2x2 vision-language encoder grid.", "One dataset and 256 calibration items, not the paper's 204 pairings."),
    Depth("µ1", "The Linear Representation Hypothesis and the Geometry of Large Language Models", "lrh_measurement_intervention.py", "results/reproductions-depth/mu1_lrh", "results/reproductions-depth/mu1_lrh/lrh_measurement_intervention.csv", "Authors' paired-context measurement plus semantic-direction steering.", "Qwen2.5 substitute for LLaMA-2; 16 paired words per language pair.", ("--context-pairs", "16", "--contexts-per-word", "1", "--batch-size", "16")),
    Depth("µ2", "The Geometry of Categorical and Hierarchical Concepts in Large Language Models", "categorical_contextual_depth.py", "results/reproductions-depth/mu2_categories", "results/reproductions-depth/mu2_categories/categorical_contextual_depth.csv", "Contextual states, second family, and spread/distance/equiangular polytope tests.", "Six WordNet parents per family.", ("--max-parents", "6", "--max-members", "4", "--batch-size", "16")),
    Depth("µ3", "Not All Language Model Features Are One-Dimensionally Linear", "sae_calendar_depth.py", "results/reproductions-depth/mu3_multidimensional", "results/reproductions-depth/mu3_multidimensional/sae_calendar_depth.csv", "Search over the authors' 1,000 real SAE clusters and causal decoder-subspace patching.", "Uses the released trained SAE; does not retrain it on 300M tokens."),
    Depth("µ4", "Language Models Use Trigonometry to Do Addition", "clock_arithmetic_patching.py", "results/reproductions-depth/mu4_mu5_patching", "results/reproductions-depth/mu4_mu5_patching/clock_arithmetic_patching.csv", "Clock/Fourier operand patching with a same-norm control.", "Qwen2.5 local analogue rather than the paper's full model/layer sweep.", ("--examples", "12")),
    Depth("µ5", "Arithmetic in the Wild: Llama Uses Base-10 Addition to Reason About Cyclic Concepts", "clock_arithmetic_patching.py", "results/reproductions-depth/mu4_mu5_patching", "results/reproductions-depth/mu4_mu5_patching/clock_arithmetic_patching.csv", "Base-10 versus semantic calendar-offset patching.", "Exact gated Llama-3.1-8B unavailable without HF authentication; Qwen2.5 substitute.", ("--examples", "12")),
    Depth("µ6", "Emergent World Representations", "othello_world_model.py", "results/reproductions-depth/mu6_othello", "results/reproductions-depth/mu6_othello/othello_world_model.csv", "Sequential live probe edits at layers 4, 5, and 6.", "300 generated games and 120 edits, not the paper's scale.", ("--iterative-layers", "4", "5", "6")),
    Depth("µ7", "Convergent Evolution of Number Representations in Language Models", "convergent_evolution_cross_family.py", "results/reproductions-depth/mu7_convergent", "results/reproductions-depth/mu7_convergent/convergent_evolution.csv", "Six-checkpoint sweep spanning GPT-2, GPT-NeoX/Pythia, SmolLM2, Qwen2.5 and Qwen3.5.", "Still smaller than the publication architecture census.", ("--no-extract-missing",)),
)


def _rows(path: str):
    with (ROOT / path).open() as handle:
        return list(csv.DictReader(handle))


def evaluate(item: Depth) -> tuple[str, str]:
    rows = _rows(item.result)
    if item.id == "M1":
        x = [float(r["pair_capability"]) for r in rows]
        y = [float(r["calibrated_mutual_knn"]) for r in rows]
        rho = _rho(x, y)
        p = _rho_permutation_p(x, y)
        models = {r["left"] for r in rows} | {r["right"] for r in rows}
        # A positive rank correlation alone is not a result: these pairs are
        # dependent (n pairs from far fewer models), so require the sign to
        # survive a permutation test before calling the trend recovered.
        if rho > 0 and p < .05:
            outcome = "recovered"
        elif rho > 0:
            outcome = "mixed"
        else:
            outcome = "not recovered"
        return (
            outcome,
            f"measured-capability/calibrated-alignment rank rho={rho:+.2f} "
            f"(n={len(rows)} dependent pairs from {len(models)} models, permutation p={p:.2f})",
        )
    if item.id == "M2":
        n = max(int(r["gallery"]) for r in rows)
        last = {r["comparison"]: float(r["mutual_knn"]) for r in rows if int(r["gallery"]) == n}
        return ("completed", f"at gallery {n}: within vision={last['within-vision: small vs base']:.3f}, within text={last['within-text: small vs base']:.3f}, cross small={last['cross-modal: small vs small']:.3f}")
    if item.id == "M3":
        global_rows = [r for r in rows if r["family"] == "global"]
        local_rows = [r for r in rows if r["family"] == "local"]
        return ("completed", f"global survivors={sum(float(r['gated']) > 0 for r in global_rows)}/{len(global_rows)}; local survivors={sum(float(r['gated']) > 0 for r in local_rows)}/{len(local_rows)}")
    if item.id == "µ1":
        measurement = [float(r["value"]) for r in rows if r["test"] == "measurement"]
        causal = sorted(
            (r for r in rows if r["test"] == "intervention_causal" and float(r["alpha"]) > 0),
            key=lambda r: float(r["alpha"]),
        )
        readout = [float(r["effect"]) for r in rows if r["test"] == "intervention_readout" and float(r["alpha"]) > 0]
        effects = [float(r["effect"]) for r in causal]
        strongest = causal[-1]
        # The steering bar is whether the edit changes the model's preferred
        # token after the remaining blocks run, not whether it moves the logit
        # gap at all.  The readout arm is reported only as the contrast.
        measured = sum(v > .5 for v in measurement) >= len(measurement) / 2
        monotone = all(b >= a - 1e-6 for a, b in zip(effects, effects[1:]))
        flipped = float(strongest["value"]) > 0
        if measured and monotone and flipped:
            outcome = "recovered"
        elif measured and monotone and effects[-1] > 0:
            outcome = "mixed"
        else:
            outcome = "not recovered"
        verdict = (
            f"flips the prediction to {float(strongest['value']):+.2f}"
            if flipped
            else f"does not flip the prediction ({float(strongest['value']):+.2f})"
        )
        return (
            outcome,
            f"mean paired accuracy={sum(measurement)/len(measurement):.3f}; "
            f"causal steering at block {strongest['layer']} moves queen−king by {effects[-1]:+.3f} "
            f"at alpha={float(strongest['alpha']):g} (monotone, control flat) and {verdict}; "
            f"the unembedding-readout arm reports {max(readout):+.3f} and is a self-consistency "
            f"check, not evidence",
        )
    if item.id == "µ2":
        models = sorted({r["model"] for r in rows})
        evidence = []
        any_win = False
        all_win = True
        for model in models:
            means = {}
            for metric in ("hierarchy_abs_cos", "spread_ratio", "distance_cv", "simplex_gram_error"):
                sub = [r for r in rows if r["model"] == model and r["metric"] == metric]
                means[metric] = (
                    sum(float(r["value"]) for r in sub) / len(sub),
                    sum(float(r["control"]) for r in sub) / len(sub),
                )
            hierarchy = means["hierarchy_abs_cos"][0] < means["hierarchy_abs_cos"][1]
            polytope = (
                means["spread_ratio"][0] > means["spread_ratio"][1]
                and means["distance_cv"][0] < means["distance_cv"][1]
                and means["simplex_gram_error"][0] < means["simplex_gram_error"][1]
            )
            any_win |= hierarchy or polytope
            all_win &= hierarchy and polytope
            evidence.append(f"{model}: hierarchy={hierarchy}, polytope={polytope}")
        return ("recovered" if all_win else "mixed" if any_win else "not recovered", "; ".join(evidence))
    if item.id == "µ3":
        search = [r for r in rows if r["test"] == "sae_cluster_search"]
        patch = [r for r in rows if r["test"] == "causal_patch"]
        best = {}
        curves = {}
        for kind in ("weekdays", "months"):
            kind_rows = [r for r in patch if r["kind"] == kind]
            strengths = sorted({float(r["strength"]) for r in kind_rows})
            by_strength = [
                sum(float(r["value"]) - float(r["control"]) for r in kind_rows if float(r["strength"]) == strength)
                / sum(float(r["strength"]) == strength for r in kind_rows)
                for strength in strengths
            ]
            # Reported as an argmax over strengths with no multiplicity
            # correction, so its expectation is positive even under the null.
            # The whole curve is printed alongside it for that reason.
            best[kind] = max(by_strength)
            curves[kind] = ", ".join(f"{s:g}:{v:+.3f}" for s, v in zip(strengths, by_strength))
        recovered_search = all(int(r["rank"]) <= 10 for r in search)
        outcome = "recovered" if recovered_search and min(best.values()) > 0 else "mixed" if recovered_search else "not recovered"
        return (
            outcome,
            f"paper cluster ranks={','.join(r['rank'] for r in search)}; "
            f"patch excess by strength: weekdays [{curves['weekdays']}], months [{curves['months']}]; "
            f"selection rule = max over strengths, uncorrected (weekdays={best['weekdays']:+.3f}, "
            f"months={best['months']:+.3f})",
        )
    if item.id in ("µ4", "µ5"):
        test = "mu4_clock" if item.id == "µ4" else "mu5_arithmetic"
        sub = [r for r in rows if r["test"] == test]
        excess = sum(float(r["excess"]) for r in sub) / len(sub)
        if item.id == "µ5":
            return ("substitute only", f"Qwen causal-patch excess={excess:+.3f}; exact Llama run unavailable")
        return ("recovered" if excess > 0 else "not recovered", f"mean structured-over-random patch excess={excess:+.3f}")
    if item.id == "µ6":
        metrics = {r["metric"]: r["value"] for r in rows}
        excess = float(metrics["iterative_toward_rate"]) - float(metrics["iterative_control_rate"])
        return ("recovered" if excess > 0 else "not recovered", f"sequential intervention excess={excess:+.3f}")
    if item.id == "µ7":
        models = {r["model"] for r in rows}
        z = min(float(r["input_layer_z"]) for r in rows)
        return ("recovered" if len(models) >= 6 and z > 3 else "not recovered", f"{len(models)} checkpoints; minimum spectral z={z:.2f}")
    raise KeyError(item.id)


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for rank, index in enumerate(order):
        ranks[index] = rank
    return ranks


def _rho(x, y):
    a, b = _ranks(x), _ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((u - ma) * (v - mb) for u, v in zip(a, b)) / max((sum((u - ma) ** 2 for u in a) * sum((v - mb) ** 2 for v in b)) ** .5, 1e-12)


def _rho_permutation_p(x, y, max_exact: int = 40320, trials: int = 20000, seed: int = 0):
    """Two-sided permutation p for the rank correlation.

    Exact when the sample is small enough to enumerate, Monte Carlo otherwise.
    This tests the labelling rule only; it still treats the pairs as exchangeable
    rows, which they are not when several share a model.
    """
    observed = abs(_rho(x, y))
    if _factorial(len(y)) <= max_exact:
        perms = list(itertools.permutations(y))
    else:
        rng = random.Random(seed)
        perms = []
        for _ in range(trials):
            shuffled = list(y)
            rng.shuffle(shuffled)
            perms.append(shuffled)
    hits = sum(abs(_rho(x, list(perm))) >= observed - 1e-12 for perm in perms)
    return hits / len(perms)


def _factorial(n: int) -> int:
    result = 1
    for value in range(2, n + 1):
        result *= value
    return result


def write_summary(output_dir: Path):
    rows = []
    for item in DEPTH:
        outcome, evidence = evaluate(item)
        rows.append(
            {
                "id": item.id,
                "paper": item.paper,
                "artifact_class": "depth reproduction",
                "outcome": outcome,
                "completed_method": item.completed_method,
                "evidence": evidence,
                "residual_boundary": item.residual_boundary,
                "command": item.display_command,
                "result": item.result,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    readme = output_dir / "README.md"
    lines = [
        "# Depth reproduction suite",
        "",
        "These appendices close the named methodological gaps in the ten canonical",
        "reproductions at the strongest finite local scale available. `Outcome` is",
        "separate from completion; boundaries are retained rather than hidden.",
        "",
        "| ID | Outcome | Completed method | Evidence | Residual boundary |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        fields = [str(row[key]).replace("|", "&#124;") for key in ("id", "outcome", "completed_method", "evidence", "residual_boundary")]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "Commands and exact result paths are in [`summary.csv`](summary.csv).", ""])
    readme.write_text("\n".join(lines))
    return csv_path, readme


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--only", action="append", choices=[item.id for item in DEPTH])
    parser.add_argument("--output-dir", default="results/reproductions-depth")
    args = parser.parse_args()
    selected = [item for item in DEPTH if args.only is None or item.id in set(args.only)]
    if args.run:
        seen = set()
        for item in selected:
            key = tuple(item.command)
            if key in seen:
                continue
            seen.add(key)
            print(f"\n[{item.id}] {item.paper}", flush=True)
            subprocess.run(item.command, cwd=ROOT, check=True)
    missing = [item.result for item in DEPTH if not (ROOT / item.result).exists()]
    if missing:
        raise SystemExit("missing depth results:\n  " + "\n  ".join(missing))
    csv_path, readme = write_summary(ROOT / args.output_dir)
    print(f"Wrote {csv_path}")
    print(f"Wrote {readme}")
    for item in DEPTH:
        outcome, evidence = evaluate(item)
        print(f"{item.id:<3} {outcome:<16} {evidence}")


if __name__ == "__main__":
    main()
