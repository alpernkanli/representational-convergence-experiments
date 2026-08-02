"""Build or verify the deterministic manifest for committed companion results."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repconvlab.provenance import sha256_file


ENTRIES = [
    {
        "id": "synthetic-metric-ontology",
        "post": "part-1",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/metric_survival_synthetic.py --output-dir results/synthetic/metric_survival",
        "source": "experiments/metric_survival_synthetic.py",
        "results": ["results/synthetic/metric_survival/metric_survival.csv", "results/synthetic/metric_survival/metric_survival.png"],
    },
    {
        "id": "synthetic-basis-change",
        "post": "part-1",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/basis_change_invariance.py --output-dir results/synthetic/basis_change",
        "source": "experiments/basis_change_invariance.py",
        "results": ["results/synthetic/basis_change/basis_change_invariance.csv", "results/synthetic/basis_change/basis_change_invariance.png"],
    },
    {
        "id": "synthetic-gallery-mirage",
        "post": "part-1",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/gallery_size_mirage.py --output-dir results/synthetic/gallery_mirage",
        "source": "experiments/gallery_size_mirage.py",
        "results": ["results/synthetic/gallery_mirage/gallery_size_mirage.csv", "results/synthetic/gallery_mirage/gallery_size_mirage.png"],
    },
    {
        "id": "synthetic-local-global",
        "post": "part-1",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/local_vs_global.py --output-dir results/synthetic/local_vs_global",
        "source": "experiments/local_vs_global.py",
        "results": ["results/synthetic/local_vs_global/local_vs_global.csv", "results/synthetic/local_vs_global/local_vs_global.png"],
    },
    {
        "id": "synthetic-decodability-geometry",
        "post": "part-1",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/functional_vs_geometric.py --output-dir results/synthetic/decodability_vs_geometry",
        "source": "experiments/functional_vs_geometric.py",
        "results": ["results/synthetic/decodability_vs_geometry/functional_vs_geometric.csv"],
    },
    {
        "id": "synthetic-present-readable",
        "post": "part-2",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/spectral_readability_control.py --output-dir results/synthetic/spectral_readability",
        "source": "experiments/spectral_readability_control.py",
        "results": ["results/synthetic/spectral_readability/spectral_readability_control.csv", "results/synthetic/spectral_readability/spectral_readability_control.png"],
    },
    {
        "id": "synthetic-spectral-geometric",
        "post": "part-1-and-2",
        "asset_type": "synthetic-control",
        "command": "python3 experiments/spectral_vs_geometric.py --output-dir results/synthetic/spectral_vs_geometric",
        "source": "experiments/spectral_vs_geometric.py",
        "results": ["results/synthetic/spectral_vs_geometric/spectral_vs_geometric.csv", "results/synthetic/spectral_vs_geometric/spectral_vs_geometric.png"],
    },
    {
        "id": "synthetic-prh-lite",
        "post": "part-1",
        "asset_type": "pipeline-smoke-test",
        "command": "python3 experiments/prh_lite_pipeline.py --dry-run --output results/synthetic/prh_lite/results.csv",
        "source": "experiments/prh_lite_pipeline.py",
        "results": ["results/synthetic/prh_lite/results.csv"],
    },
    {
        "id": "m1-prh",
        "post": "part-1",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/prh_capability_curve.py --output-dir results/reproductions/m1_prh",
        "source": "experiments/prh_capability_curve.py",
        "results": ["results/reproductions/m1_prh/prh_capability.csv", "results/reproductions/m1_prh/prh_capability.png"],
        "provenance": "Legacy caches; model revisions were not recorded when extracted.",
    },
    {
        "id": "m2-cave",
        "post": "part-1",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/cave_real_gallery.py --output-dir results/reproductions/m2_cave",
        "source": "experiments/cave_real_gallery.py",
        "results": ["results/reproductions/m2_cave/cave_real_gallery.csv", "results/reproductions/m2_cave/cave_real_gallery.png"],
        "provenance": "Flickr8k, DINOv2-small, contra-bottleneck T5; legacy caches lack revision sidecars.",
    },
    {
        "id": "m3-aristotelian",
        "post": "part-1",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/aristotelian_crossmodal.py --output-dir results/reproductions/m3_aristotelian",
        "source": "experiments/aristotelian_crossmodal.py",
        "results": ["results/reproductions/m3_aristotelian/aristotelian_crossmodal.csv", "results/reproductions/m3_aristotelian/aristotelian_crossmodal.png"],
        "provenance": "Uses the same independent Flickr8k caches as M2 and the authors' vendored Algorithm 1 calibration; the reported global/local split is not recovered.",
    },
    {
        "id": "mu1-lrh",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/lrh_concept_directions.py --output-dir results/reproductions/mu1_lrh",
        "source": "experiments/lrh_concept_directions.py",
        "results": ["results/reproductions/mu1_lrh/concept_orthogonality.csv", "results/reproductions/mu1_lrh/concept_orthogonality.png"],
        "provenance": "Qwen/Qwen3.5-4B plus the paper's vendored word-pair files.",
    },
    {
        "id": "mu2-categories",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/categorical_geometry.py --output-dir results/reproductions/mu2_categories",
        "source": "experiments/categorical_geometry.py",
        "results": ["results/reproductions/mu2_categories/categorical_geometry.csv", "results/reproductions/mu2_categories/categorical_geometry.png"],
        "provenance": "Qwen/Qwen3.5-4B and WordNet; leave-one-child-out parent and matched simplex controls.",
    },
    {
        "id": "mu3-circular-features",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/multidimensional_calendar.py --output-dir results/reproductions/mu3_multidimensional",
        "source": "experiments/multidimensional_calendar.py",
        "results": [
            "results/reproductions/mu3_multidimensional/multidimensional_calendar.csv",
            "results/reproductions/mu3_multidimensional/multidimensional_calendar.png",
        ],
        "provenance": "Qwen3.5-4B task-conditioned activations over the paper's full weekday/month prompt grids; duration-held-out, shuffled-label and rank-1 controls.",
    },
    {
        "id": "mu4-helix",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/helix_fit.py --output-dir results/reproductions/mu4_helix",
        "source": "experiments/helix_fit.py",
        "results": ["results/reproductions/mu4_helix/helix_fit.csv", "results/reproductions/mu4_helix/helix_fit.png"],
        "provenance": "Legacy Qwen3.5-4B/9B caches over integer tokens 0-100.",
    },
    {
        "id": "mu5-arithmetic",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/arithmetic_disguise.py --output-dir results/reproductions/mu5_arithmetic",
        "source": "experiments/arithmetic_disguise.py",
        "results": ["results/reproductions/mu5_arithmetic/arithmetic_disguise.csv", "results/reproductions/mu5_arithmetic/arithmetic_disguise.png"],
        "provenance": "Qwen3.5-4B; matched integer-only control extracted from data/prompts/integer_mention_control.txt.",
    },
    {
        "id": "mu6-othello",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/othello_world_model.py --output-dir results/reproductions/mu6_othello",
        "source": "experiments/othello_world_model.py",
        "results": ["results/reproductions/mu6_othello/othello_world_model.csv", "results/reproductions/mu6_othello/othello_world_model.png"],
        "provenance": "Authors' Othello-GPT checkpoint; locally generated legal games; game-held-out probe split.",
    },
    {
        "id": "mu7-convergent-evolution",
        "post": "part-2",
        "asset_type": "reduced-reproduction",
        "command": "python3 experiments/convergent_evolution_cross_family.py --output-dir results/reproductions/mu7_convergent",
        "source": "experiments/convergent_evolution_cross_family.py",
        "results": [
            "results/reproductions/mu7_convergent/convergent_evolution.csv",
            "results/reproductions/mu7_convergent/convergent_evolution.png",
        ],
        "provenance": "GPT-2 and Qwen3.5-4B layer caches over the identical integer prompt sequence; period-2/5/10 permutation nulls and held-out probes.",
    },
    {
        "id": "depth-m1-measured-capability",
        "post": "part-1",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/prh_benchmark_curve.py --max-bytes 6000 --output-dir results/reproductions-depth/m1_prh",
        "source": "experiments/prh_benchmark_curve.py",
        "results": ["results/reproductions-depth/m1_prh/prh_benchmark_curve.csv", "results/reproductions-depth/m1_prh/prh_benchmark_curve.png"],
        "provenance": "GPT-2, Pythia-410M, SmolLM2-360M and Qwen2.5-1.5B; measured 1-bits/byte on a fixed 6KB vendored prose corpus.",
    },
    {
        "id": "depth-m2-independent-controls",
        "post": "part-1",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/cave_depth_controls.py --output-dir results/reproductions-depth/m2_m3_cave",
        "source": "experiments/cave_depth_controls.py",
        "results": ["results/reproductions-depth/m2_m3_cave/cave_depth_controls.csv", "results/reproductions-depth/m2_m3_cave/cave_depth_controls.png"],
        "provenance": "Flickr8k; DINOv2-small/base and contra-bottleneck T5-small/base; 1,500-image ceiling.",
    },
    {
        "id": "depth-m3-calibrated-grid",
        "post": "part-1",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/cave_depth_controls.py --output-dir results/reproductions-depth/m2_m3_cave",
        "source": "experiments/cave_depth_controls.py",
        "results": ["results/reproductions-depth/m2_m3_cave/aristotelian_depth_sweep.csv", "results/reproductions-depth/m2_m3_cave/aristotelian_depth_sweep.png"],
        "provenance": "2x2 independent vision/language encoder grid; 256 items and 200 row permutations.",
    },
    {
        "id": "depth-mu1-measurement-steering",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/lrh_measurement_intervention.py --context-pairs 16 --contexts-per-word 1 --batch-size 16 --output-dir results/reproductions-depth/mu1_lrh",
        "source": "experiments/lrh_measurement_intervention.py",
        "results": ["results/reproductions-depth/mu1_lrh/lrh_measurement_intervention.csv", "results/reproductions-depth/mu1_lrh/lrh_measurement_intervention.png"],
        "provenance": "Qwen2.5-1.5B plus the authors' paired multilingual contexts and word-pair files.",
    },
    {
        "id": "depth-mu2-contextual-polytopes",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/categorical_contextual_depth.py --max-parents 6 --max-members 4 --batch-size 16 --output-dir results/reproductions-depth/mu2_categories",
        "source": "experiments/categorical_contextual_depth.py",
        "results": ["results/reproductions-depth/mu2_categories/categorical_contextual_depth.csv", "results/reproductions-depth/mu2_categories/categorical_contextual_depth.png"],
        "provenance": "Contextual GPT-2 and Qwen2.5 states over a fixed WordNet hierarchy subset.",
    },
    {
        "id": "depth-mu3-sae-patching",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/sae_calendar_depth.py --output-dir results/reproductions-depth/mu3_multidimensional",
        "source": "experiments/sae_calendar_depth.py",
        "results": ["results/reproductions-depth/mu3_multidimensional/sae_calendar_depth.csv", "results/reproductions-depth/mu3_multidimensional/sae_calendar_depth.png"],
        "provenance": "Authors' public GPT-2 layer-7 SAE and exact released 1,000-cluster file; fresh contexts and causal patch sweep.",
    },
    {
        "id": "depth-mu4-clock-patching",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/clock_arithmetic_patching.py --examples 12 --output-dir results/reproductions-depth/mu4_mu5_patching",
        "source": "experiments/clock_arithmetic_patching.py",
        "results": ["results/reproductions-depth/mu4_mu5_patching/clock_arithmetic_patching.csv", "results/reproductions-depth/mu4_mu5_patching/clock_arithmetic_patching.png"],
        "provenance": "Qwen2.5-1.5B Fourier/helix operand edits and same-norm random controls.",
    },
    {
        "id": "depth-mu5-base10-patching",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/clock_arithmetic_patching.py --examples 12 --output-dir results/reproductions-depth/mu4_mu5_patching",
        "source": "experiments/clock_arithmetic_patching.py",
        "results": ["results/reproductions-depth/mu4_mu5_patching/clock_arithmetic_patching.csv", "results/reproductions-depth/mu4_mu5_patching/clock_arithmetic_patching.png"],
        "provenance": "Qwen2.5 substitute only; exact gated Llama-3.1-8B remains unavailable without user HF authentication.",
    },
    {
        "id": "depth-mu6-sequential-othello",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/othello_world_model.py --iterative-layers 4 5 6 --output-dir results/reproductions-depth/mu6_othello",
        "source": "experiments/othello_world_model.py",
        "results": ["results/reproductions-depth/mu6_othello/othello_world_model.csv", "results/reproductions-depth/mu6_othello/othello_world_model.png"],
        "provenance": "Authors' Othello-GPT checkpoint; live sequential edits at layers 4, 5 and 6.",
    },
    {
        "id": "depth-mu7-architecture-sweep",
        "post": "part-2",
        "asset_type": "depth-reproduction",
        "command": "python3 experiments/convergent_evolution_cross_family.py --no-extract-missing --output-dir results/reproductions-depth/mu7_convergent",
        "source": "experiments/convergent_evolution_cross_family.py",
        "results": ["results/reproductions-depth/mu7_convergent/convergent_evolution.csv", "results/reproductions-depth/mu7_convergent/convergent_evolution.png"],
        "provenance": "Six checkpoints spanning GPT-2, GPT-NeoX/Pythia, SmolLM2, Qwen2.5 and Qwen3.5.",
    },
    {
        "id": "depth-reproduction-summary",
        "post": "part-1-and-2",
        "asset_type": "evidence-ledger",
        "command": "python3 scripts/depth_reproduction_suite.py",
        "source": "scripts/depth_reproduction_suite.py",
        "results": ["results/reproductions-depth/summary.csv", "results/reproductions-depth/README.md"],
        "provenance": "Generated from the ten depth result rows; records residual scale/model-access boundaries.",
    },
    {
        "id": "reproduction-summary",
        "post": "part-1-and-2",
        "asset_type": "evidence-ledger",
        "command": "python3 scripts/reproduction_suite.py",
        "source": "scripts/reproduction_suite.py",
        "results": [
            "results/reproductions/summary.csv",
            "results/reproductions/README.md",
        ],
        "provenance": "Generated from the ten canonical result CSVs; separates artifact class from empirical outcome.",
    },
]


def build_manifest() -> dict:
    entries = []
    for entry in ENTRIES:
        source = ROOT / entry["source"]
        result_rows = []
        for raw_path in entry["results"]:
            path = ROOT / raw_path
            if not path.exists():
                raise FileNotFoundError(f"missing canonical result: {raw_path}")
            result_rows.append({"path": raw_path, "sha256": sha256_file(path)})
        entries.append(
            {
                **{key: value for key, value in entry.items() if key != "results"},
                "source_sha256": sha256_file(source),
                "results": result_rows,
            }
        )
    return {
        "schema_version": 1,
        "source_revision": _source_revision(),
        "entries": entries,
    }


def _source_revision() -> str:
    """The commit these results were generated at.

    This is HEAD at generation time, so it names the commit *before* the one
    that carries the regenerated manifest.  ``-dirty`` means the working tree
    had uncommitted changes and the revision does not pin anything.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown (not a git checkout)"
    return f"{head}-dirty" if dirty else head


def verify(path: Path) -> None:
    manifest = json.loads(path.read_text())
    errors = []
    for entry in manifest["entries"]:
        source = ROOT / entry["source"]
        if not source.exists() or sha256_file(source) != entry["source_sha256"]:
            errors.append(f"{entry['id']}: source hash mismatch")
        for result in entry["results"]:
            artifact = ROOT / result["path"]
            if not artifact.exists():
                errors.append(f"{entry['id']}: missing {result['path']}")
            elif sha256_file(artifact) != result["sha256"]:
                errors.append(f"{entry['id']}: result hash mismatch for {result['path']}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(manifest['entries'])} companion entries from {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/manifest.json")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = ROOT / args.output
    if args.verify:
        verify(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_manifest(), indent=2, sort_keys=True) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
