.PHONY: install install-locked test demo companion companion-real reproduce-all reproduce-depth depth-summary atlas fetch-models fetch-papers verify-results figures real-figures aristotelian-crossmodal spectral-readability spikes-circles helix lrh categorical prh-curve arithmetic othello cave-real synthetic gallery-size local-vs-global basis-invariance functional-vs-geometric spectral-vs-geometric prh-lite ui notebook notebooks-exec clean

install:
	python3 -m pip install -e . -r requirements.txt

install-locked:
	python3 -m pip install -e . -r requirements-lock.txt

test:
	python3 -m pytest -q

demo: synthetic gallery-size local-vs-global basis-invariance functional-vs-geometric spectral-vs-geometric prh-lite

# Cache-free, public companion evidence. Model-backed canonical results are
# committed under results/reproductions/ and verified by the final command.
companion:
	python3 experiments/metric_survival_synthetic.py --output-dir results/synthetic/metric_survival
	python3 experiments/basis_change_invariance.py --output-dir results/synthetic/basis_change
	python3 experiments/gallery_size_mirage.py --output-dir results/synthetic/gallery_mirage
	python3 experiments/local_vs_global.py --output-dir results/synthetic/local_vs_global
	python3 experiments/functional_vs_geometric.py --output-dir results/synthetic/decodability_vs_geometry
	python3 experiments/spectral_vs_geometric.py --output-dir results/synthetic/spectral_vs_geometric
	python3 experiments/spectral_readability_control.py --output-dir results/synthetic/spectral_readability
	python3 experiments/prh_lite_pipeline.py --dry-run --output results/synthetic/prh_lite/results.csv
	python3 scripts/results_manifest.py

companion-real:
	python3 experiments/prh_capability_curve.py --output-dir results/reproductions/m1_prh
	python3 experiments/cave_real_gallery.py --output-dir results/reproductions/m2_cave
	python3 experiments/aristotelian_crossmodal.py --output-dir results/reproductions/m3_aristotelian
	python3 experiments/lrh_concept_directions.py --output-dir results/reproductions/mu1_lrh
	python3 experiments/categorical_geometry.py --output-dir results/reproductions/mu2_categories
	python3 experiments/multidimensional_calendar.py --output-dir results/reproductions/mu3_multidimensional
	python3 experiments/helix_fit.py --output-dir results/reproductions/mu4_helix
	python3 experiments/arithmetic_disguise.py --output-dir results/reproductions/mu5_arithmetic
	python3 experiments/othello_world_model.py --output-dir results/reproductions/mu6_othello
	python3 experiments/convergent_evolution_cross_family.py --output-dir results/reproductions/mu7_convergent
	python3 scripts/reproduction_suite.py
	python3 scripts/results_manifest.py

reproduce-all:
	python3 scripts/reproduction_suite.py --run
	python3 scripts/results_manifest.py

reproduce-depth:
	python3 scripts/depth_reproduction_suite.py --run
	python3 scripts/results_manifest.py

depth-summary:
	python3 scripts/depth_reproduction_suite.py
	python3 scripts/evidence_atlas.py

atlas:
	python3 scripts/evidence_atlas.py

# This lab hosts no weights. These are the models the gated experiments expect
# in the local Hugging Face cache; see docs/runbook.md for what each one serves.
fetch-models:
	hf download Qwen/Qwen2.5-1.5B-Instruct
	hf download openai-community/gpt2
	hf download EleutherAI/pythia-410m
	hf download HuggingFaceTB/SmolLM2-360M-Instruct
	hf download Qwen/Qwen3.5-4B

fetch-papers:
	python3 scripts/fetch_papers.py all
	python3 scripts/fetch_papers.py --source

verify-results:
	python3 scripts/results_manifest.py --verify

figures: synthetic gallery-size local-vs-global basis-invariance spectral-vs-geometric

# Not part of `figures`: reads machine-local calibrated CSVs under outputs/real/
# (produced by real_embedding_smoke.py --calibrate), which are gitignored.
real-figures:
	python3 experiments/plot_real_spectral_vs_geometric.py

aristotelian-crossmodal:
	python3 experiments/aristotelian_crossmodal.py

spectral-readability:
	python3 experiments/spectral_readability_control.py

# Paper reproductions. These need machine-local model weights or cached
# embeddings, so they stay out of `figures` and `demo`.
# See docs/reproductions.md for what each one does and does not reproduce.
spikes-circles:
	python3 experiments/spikes_and_circles.py

helix:
	python3 experiments/helix_fit.py

lrh:
	python3 experiments/lrh_concept_directions.py

categorical:
	python3 experiments/categorical_geometry.py

prh-curve:
	python3 experiments/prh_capability_curve.py

arithmetic:
	python3 experiments/arithmetic_disguise.py

othello:
	python3 experiments/othello_world_model.py

cave-real:
	python3 experiments/cave_real_gallery.py

synthetic:
	python3 experiments/metric_survival_synthetic.py

gallery-size:
	python3 experiments/gallery_size_mirage.py

local-vs-global:
	python3 experiments/local_vs_global.py

basis-invariance:
	python3 experiments/basis_change_invariance.py

functional-vs-geometric:
	python3 experiments/functional_vs_geometric.py

spectral-vs-geometric:
	python3 experiments/spectral_vs_geometric.py

prh-lite:
	python3 experiments/prh_lite_pipeline.py --dry-run

ui:
	streamlit run ui/app.py

notebook:
	jupyter lab notebooks/

# Re-execute all five thematic notebooks top-to-bottom (outputs are committed).
notebooks-exec:
	python3 -m jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb

clean:
	rm -rf outputs/ .pytest_cache/
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
