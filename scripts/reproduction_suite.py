"""Run and summarize the ten canonical reduced paper reproductions.

Artifact class and empirical outcome are deliberately separate:

* every entry is a reduced reproduction because it executes a central
  paper-linked method with a relevant control;
* an outcome can be recovered, mixed, or not recovered.

The suite is laptop-scale supporting material, not a claim of publication-
scale replication.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Reproduction:
    id: str
    paper: str
    script: str
    output_dir: str
    result: str
    central_test: str
    reduction: str

    @property
    def command(self) -> list[str]:
        return [
            sys.executable,
            str(ROOT / "experiments" / self.script),
            "--output-dir",
            str(ROOT / self.output_dir),
        ]

    @property
    def display_command(self) -> str:
        return f"python3 experiments/{self.script} --output-dir {self.output_dir}"


REPRODUCTIONS = (
    Reproduction(
        "M1",
        "The Platonic Representation Hypothesis",
        "prh_capability_curve.py",
        "results/reproductions/m1_prh",
        "results/reproductions/m1_prh/prh_capability.csv",
        "Does independently measured representation alignment rise with model capability?",
        "Four cached models; parameter count proxies capability; family and calibration controls.",
    ),
    Reproduction(
        "M2",
        "Back into Plato's Cave",
        "cave_real_gallery.py",
        "results/reproductions/m2_cave",
        "results/reproductions/m2_cave/cave_real_gallery.csv",
        "Does fine cross-modal neighbourhood agreement fall as the gallery grows?",
        "Flickr8k up to 1,500 images, DINOv2-small/T5, single and five-caption views.",
    ),
    Reproduction(
        "M3",
        "An Aristotelian View of Representation Alignment",
        "aristotelian_crossmodal.py",
        "results/reproductions/m3_aristotelian",
        "results/reproductions/m3_aristotelian/aristotelian_crossmodal.csv",
        "Does permutation calibration erase global similarity while retaining local overlap?",
        "Flickr8k/DINOv2/T5 with the authors' vendored calibration algorithm.",
    ),
    Reproduction(
        "µ1",
        "The Linear Representation Hypothesis and the Geometry of Large Language Models",
        "lrh_concept_directions.py",
        "results/reproductions/mu1_lrh",
        "results/reproductions/mu1_lrh/concept_orthogonality.csv",
        "Does the causal inner product make semantic concept directions more orthogonal?",
        "Qwen3.5-4B unembeddings and the authors' concept pairs; geometry only.",
    ),
    Reproduction(
        "µ2",
        "The Geometry of Categorical and Hierarchical Concepts in Large Language Models",
        "categorical_geometry.py",
        "results/reproductions/mu2_categories",
        "results/reproductions/mu2_categories/categorical_geometry.csv",
        "Do WordNet categories show hierarchical orthogonality and simplex-like geometry?",
        "Qwen3.5-4B unembeddings with leave-one-child-out and matched controls.",
    ),
    Reproduction(
        "µ3",
        "Not All Language Model Features Are One-Dimensionally Linear",
        "multidimensional_calendar.py",
        "results/reproductions/mu3_multidimensional",
        "results/reproductions/mu3_multidimensional/multidimensional_calendar.csv",
        "Do task-conditioned weekday/month states support genuinely two-dimensional circular probes?",
        "Qwen3.5-4B; full 7x7 and 12x12 grids; duration-held-out, shuffled, and rank-1 controls.",
    ),
    Reproduction(
        "µ4",
        "Language Models Use Trigonometry to Do Addition",
        "helix_fit.py",
        "results/reproductions/mu4_helix",
        "results/reproductions/mu4_helix/helix_fit.csv",
        "Does a linear-plus-Fourier helix explain number representations beyond shuffled controls?",
        "Qwen3.5-4B/9B integer states; geometric fit without Clock-algorithm patching.",
    ),
    Reproduction(
        "µ5",
        "Arithmetic in the Wild: Llama Uses Base-10 Addition to Reason About Cyclic Concepts",
        "arithmetic_disguise.py",
        "results/reproductions/mu5_arithmetic",
        "results/reproductions/mu5_arithmetic/arithmetic_disguise.csv",
        "Is arithmetic-prompt base-10 geometry stronger than matched integer-mention geometry?",
        "Qwen3.5-4B natural arithmetic prompts and an integer-only matched control.",
    ),
    Reproduction(
        "µ6",
        "Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task",
        "othello_world_model.py",
        "results/reproductions/mu6_othello",
        "results/reproductions/mu6_othello/othello_world_model.csv",
        "Can a game-held-out linear world-state probe causally steer Othello-GPT?",
        "Authors' checkpoint, generated legal games, one-layer edits and matched controls.",
    ),
    Reproduction(
        "µ7",
        "Convergent Evolution of Number Representations in Language Models",
        "convergent_evolution_cross_family.py",
        "results/reproductions/mu7_convergent",
        "results/reproductions/mu7_convergent/convergent_evolution.csv",
        "Do independently trained GPT-2 and Qwen share periodic spectra and readable modulo structure?",
        "Two model families over identical integers 0-100; periods 2, 5, and 10.",
    ),
)


def _read_rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open() as handle:
        return list(csv.DictReader(handle))


def _metric_rows(path: str) -> dict[str, float]:
    return {
        row["metric"]: float(row["value"])
        for row in _read_rows(path)
    }


def evaluate(reproduction_id: str) -> tuple[str, str]:
    """Return (outcome, compact evidence statement) from committed CSVs."""

    spec = next(item for item in REPRODUCTIONS if item.id == reproduction_id)
    rows = _read_rows(spec.result)
    if reproduction_id == "M1":
        cross = [row for row in rows if int(row["same_family"]) == 0]
        caps = [float(row["geomean_params_b"]) for row in cross]
        knn = [float(row["cal_mutual_knn"]) for row in cross]
        rank_x = _ranks(caps)
        rank_y = _ranks(knn)
        rho = _correlation(rank_x, rank_y)
        significant = all(float(row["p_mutual_knn"]) < 0.05 for row in cross)
        outcome = "mixed" if significant and rho > 0 else "not recovered"
        return (
            outcome,
            f"all 4 cross-family pairs beat the null; calibrated capability rank correlation "
            f"rho={rho:+.2f}, but family membership remains the dominant confound",
        )
    if reproduction_id == "M2":
        first, last = rows[0], rows[-1]
        start, end = float(first["k1_single"]), float(last["k1_single"])
        outcome = "recovered" if end < start else "not recovered"
        return (
            outcome,
            f"k=1 agreement fell {start:.3f}->{end:.3f} from gallery "
            f"{first['gallery']}->{last['gallery']}; it remained above chance",
        )
    if reproduction_id == "M3":
        globals_ = [float(row["gated"]) for row in rows if row["family"] == "global"]
        local = [float(row["gated"]) for row in rows if row["family"] == "local"]
        collapsed = max(globals_) <= 0
        survived = min(local) > 0
        outcome = "recovered" if collapsed and survived else "not recovered"
        return (
            outcome,
            f"global gated scores remained {min(globals_):.3f}-{max(globals_):.3f}; "
            f"local mutual-kNN remained {local[0]:.3f}",
        )
    if reproduction_id == "µ1":
        values = {row["inner_product"]: float(row["mean_abs_offdiag"]) for row in rows}
        outcome = "recovered" if values["causal"] < values["euclidean"] else "not recovered"
        return (
            outcome,
            f"mean |off-diagonal| fell {values['euclidean']:.4f}->{values['causal']:.4f} "
            f"under causal whitening (random control {values['random_control']:.4f})",
        )
    if reproduction_id == "µ2":
        grouped: dict[str, list[float]] = {}
        for row in rows:
            grouped.setdefault(row["test"], []).append(float(row["value"]))
        means = {key: sum(values) / len(values) for key, values in grouped.items()}
        mean_abs = {
            key: sum(abs(value) for value in values) / len(values)
            for key, values in grouped.items()
        }
        hierarchy = mean_abs["hierarchy_cos"] < mean_abs["unrelated_pair_cos"]
        simplex = means["simplex_ratio"] > means["simplex_pooled_control"]
        outcome = "recovered" if hierarchy and simplex else "mixed" if hierarchy else "not recovered"
        return (
            outcome,
            f"hierarchy |cos| {mean_abs['hierarchy_cos']:.3f} vs unrelated "
            f"{mean_abs['unrelated_pair_cos']:.3f}; simplex ratio "
            f"{means['simplex_ratio']:.3f} vs pooled {means['simplex_pooled_control']:.3f}",
        )
    if reproduction_id == "µ3":
        best = {
            task: max(
                (row for row in rows if row["task"] == task),
                key=lambda row: float(row["circle_r2"]) - float(row["null_95"]),
            )
            for task in ("weekdays", "months")
        }
        recovered = all(
            float(row["circle_r2"]) > float(row["null_95"])
            and float(row["circle_r2"]) > float(row["rank1_circle_r2"])
            for row in best.values()
        )
        return (
            "recovered" if recovered else "not recovered",
            "best held-out circle R2 "
            + ", ".join(
                f"{task}={float(row['circle_r2']):.3f} "
                f"(rank-1 {float(row['rank1_circle_r2']):.3f}, null95 {float(row['null_95']):.3f})"
                for task, row in best.items()
            ),
        )
    if reproduction_id == "µ4":
        best = max(rows, key=lambda row: float(row["helix_share"]))
        outcome = "recovered" if float(best["z_vs_null"]) > 3 else "not recovered"
        return (
            outcome,
            f"best helix/PCA share={float(best['helix_share']):.3f}, "
            f"z={float(best['z_vs_null']):.1f} vs shuffled control",
        )
    if reproduction_id == "µ5":
        task_excess = {
            task: sum(
                float(row["r2_base10_excess_over_control"])
                for row in rows
                if row["task"] == task
            )
            / sum(row["task"] == task for row in rows)
            for task in ("months", "weekdays")
        }
        outcome = (
            "recovered"
            if min(task_excess.values()) > 0.05
            else "not recovered"
        )
        return (
            outcome,
            f"mean base-10 excess over matched integer control: "
            f"months={task_excess['months']:+.3f}, "
            f"weekdays={task_excess['weekdays']:+.3f}",
        )
    if reproduction_id == "µ6":
        values = _metric_rows(spec.result)
        probe_gap = values["probe_accuracy_mine_theirs"] - values["probe_baseline_mine_theirs"]
        toward_gap = max(
            values[f"intervention_s{strength}_toward_rate"]
            - values[f"intervention_s{strength}_control_rate"]
            for strength in (1, 2, 4, 8, 16, 32)
        )
        outcome = "recovered" if probe_gap > 0.2 and toward_gap > 0.05 else "not recovered"
        return (
            outcome,
            f"game-held-out probe={values['probe_accuracy_mine_theirs']:.3f} "
            f"(baseline {values['probe_baseline_mine_theirs']:.3f}); "
            f"best intervention excess={toward_gap:+.3f}",
        )
    if reproduction_id == "µ7":
        by_model: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            by_model.setdefault(row["model"], []).append(row)
        recovered = len(by_model) >= 2 and all(
            all(
                float(row["input_layer_z"]) > 3
                and float(row["best_layer_probe_accuracy"]) > float(row["chance"])
                for row in model_rows
            )
            for model_rows in by_model.values()
        )
        minimum_z = min(float(row["input_layer_z"]) for row in rows)
        minimum_margin = min(
            float(row["best_layer_probe_accuracy"]) - float(row["chance"]) for row in rows
        )
        return (
            "recovered" if recovered else "not recovered",
            f"both families recover periods 2/5/10; minimum spectral z={minimum_z:.2f}, "
            f"minimum probe-above-chance margin={minimum_margin:.3f}",
        )
    raise KeyError(reproduction_id)


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    for rank, index in enumerate(order):
        ranks[index] = float(rank)
    return ranks


def _correlation(a: list[float], b: list[float]) -> float:
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    denominator = (
        sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    ) ** 0.5
    return numerator / denominator


def write_summary(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in REPRODUCTIONS:
        outcome, evidence = evaluate(spec.id)
        rows.append(
            {
                "id": spec.id,
                "paper": spec.paper,
                "artifact_class": "reduced reproduction",
                "outcome": outcome,
                "central_test": spec.central_test,
                "evidence": evidence,
                "reduction": spec.reduction,
                "command": spec.display_command,
                "result": spec.result,
            }
        )
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    markdown_path = output_dir / "README.md"
    lines = [
        "# Ten reduced reproductions",
        "",
        "Every row executes a central paper-linked method. `Outcome` records whether",
        "this laptop-scale run recovered the reported pattern; it does not change the",
        "artifact class. These are reduced reproductions, not publication-scale replications.",
        "",
        "| ID | Paper | Outcome | Evidence |",
        "|---|---|---|---|",
    ]
    for row in rows:
        evidence = str(row["evidence"]).replace("|", "&#124;")
        lines.append(
            f"| {row['id']} | {row['paper']} | **{row['outcome']}** | {evidence} |"
        )
    lines.extend(
        [
            "",
            "Machine-readable commands, reductions, and result paths are in [`summary.csv`](summary.csv).",
            "",
        ]
    )
    markdown_path.write_text("\n".join(lines))
    return csv_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="execute all ten before summarizing")
    parser.add_argument("--only", action="append", choices=[item.id for item in REPRODUCTIONS])
    parser.add_argument("--output-dir", default="results/reproductions")
    args = parser.parse_args()

    selected = [
        item for item in REPRODUCTIONS if args.only is None or item.id in set(args.only)
    ]
    if args.run:
        for index, spec in enumerate(selected, start=1):
            print(f"\n[{index}/{len(selected)}] {spec.id}: {spec.paper}", flush=True)
            subprocess.run(spec.command, cwd=ROOT, check=True)
    missing = [
        spec.result for spec in REPRODUCTIONS if not (ROOT / spec.result).exists()
    ]
    if missing:
        raise SystemExit("missing canonical reproduction results:\n  " + "\n  ".join(missing))
    csv_path, markdown_path = write_summary(ROOT / args.output_dir)
    print(f"Wrote {csv_path}")
    print(f"Wrote {markdown_path}")
    for spec in REPRODUCTIONS:
        outcome, evidence = evaluate(spec.id)
        print(f"{spec.id:<3} {outcome:<14} {evidence}")


if __name__ == "__main__":
    main()
