"""Generate the combined ten-paper evidence atlas from both outcome ledgers.

The lab measures each paper twice: a canonical reduced reproduction and a
depth follow-up.  Those live in separate ledgers because they are separate
contracts, which left readers reconciling two tables by hand.  This writes the
single table, derived from both, so it cannot drift from what was measured.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REDUCED = ROOT / "results/reproductions/summary.csv"
DEPTH = ROOT / "results/reproductions-depth/summary.csv"
OUTPUT = ROOT / "docs/evidence-atlas.md"

# Figures worth putting in front of a reader who reads nothing else.
FIGURES = (
    (
        "results/synthetic/spectral_vs_geometric/spectral_vs_geometric.png",
        "Spectral agreement and geometric agreement come apart. Two systems can "
        "share an eigenvalue profile while their neighbourhoods disagree, which "
        "is why a spectral match alone is not convergence.",
    ),
    (
        "results/reproductions-depth/m2_m3_cave/cave_depth_controls.png",
        "Cross-modal agreement decays with gallery size while within-modality "
        "controls hold. The headline convergence number is partly a "
        "small-gallery effect.",
    ),
    (
        "results/reproductions-depth/mu1_lrh/lrh_measurement_intervention.png",
        "The same concept direction, read two ways. Through the unembedding it "
        "flips the prediction; injected mid-model it barely moves it. The gap "
        "between the two curves is the result.",
    ),
    (
        "results/reproductions-depth/mu6_othello/othello_world_model.png",
        "Sequential probe edits move Othello-GPT's play toward the "
        "counterfactual board, 29.2% versus 1.7% for the control.",
    ),
)

LABELS = {
    "recovered": "recovered",
    "mixed": "mixed",
    "not recovered": "not recovered",
    "completed": "completed",
    "substitute only": "substitute only",
}


def _rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def main() -> None:
    reduced, depth = _rows(REDUCED), _rows(DEPTH)
    lines = [
        "# Evidence Atlas",
        "",
        "Every paper in the canon, what was measured, and how strong the result",
        "actually is. Generated from both outcome ledgers by",
        "[`scripts/evidence_atlas.py`](../scripts/evidence_atlas.py): edit those",
        "runs, not this file.",
        "",
        "Two labels per paper, because each is measured twice: a **reduced**",
        "reproduction of the central claim at laptop scale, and a **depth**",
        "follow-up that adds one stronger test. They disagree in places, and",
        "where they do, the depth column is the later and better-controlled one.",
        "",
        "`recovered` means the paper's effect showed up under this lab's control.",
        "`mixed` means part of it did. `not recovered` means it did not, on this",
        "reduction, which is a statement about the reduction, not about the",
        "paper. `completed` means the method ran and reported, with no pass/fail",
        "claim attached. `substitute only` means the exact model was unavailable",
        "and the substitute was uninformative.",
        "",
        "| Paper | Reduced | Depth | What the depth run measured |",
        "| --- | --- | --- | --- |",
    ]
    for key in depth:
        low = reduced.get(key, {})
        paper = depth[key]["paper"]
        lines.append(
            f"| **{key}** {paper} "
            f"| {LABELS.get(low.get('outcome', ''), low.get('outcome', '—'))} "
            f"| **{LABELS.get(depth[key]['outcome'], depth[key]['outcome'])}** "
            f"| {depth[key]['evidence']} |"
        )

    lines += [
        "",
        "## Where the two ledgers disagree",
        "",
    ]
    for key in depth:
        low = reduced.get(key, {}).get("outcome")
        high = depth[key]["outcome"]
        # "completed" attaches no pass/fail claim, so it cannot contradict
        # anything; listing it as a disagreement would invent a conflict.
        if low and low != high and "completed" not in (low, high):
            lines.append(
                f"- **{key}**: reduced says *{low}*, depth says *{high}*. "
                f"{depth[key]['residual_boundary']}"
            )

    lines += [
        "",
        "## Four figures",
        "",
    ]
    for path, caption in FIGURES:
        if not (ROOT / path).exists():
            continue
        lines += [f"![{Path(path).stem}](../{path})", "", caption, ""]

    lines += [
        "## What this lab does not claim",
        "",
        "Every result here is laptop-scale. None of it is a publication-scale",
        "replication, and a `not recovered` label never means the original paper",
        "is wrong: it means the effect did not survive this particular",
        "reduction, which is usually smaller, on different models, with fewer",
        "samples. The per-paper residual boundaries in",
        "[`docs/reproductions.md`](reproductions.md) say what each reduction gave",
        "up.",
        "",
        "Two known provenance gaps: M2/M3 input ordering is legacy and not",
        "reconstructible, and µ3's positive weekday number is an uncorrected",
        "maximum over four patch strengths. Both are stated where they appear.",
        "",
    ]
    OUTPUT.write_text("\n".join(lines))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
