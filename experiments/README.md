# Experiments

Each experiment is a small runnable question supporting one of the two essays
or a named future extension. The goal is not a general-purpose exploration
suite.

Use:

```bash
make demo     # smoke-run the current lab
make figures  # regenerate the canonical public PNG figures
make companion # regenerate the committed cache-free evidence bundle
make reproduce-all # execute the ten canonical reduced reproductions
make reproduce-depth # execute the ten stronger depth appendices
```

Scratch outputs go under gitignored `outputs/`; canonical small results live
under committed `results/`.

## Experiment Index

| Script | Question | Command | Main outputs | Current role |
| --- | --- | --- | --- | --- |
| `metric_survival_synthetic.py` | Which metrics survive which controlled transformations? | `python3 experiments/metric_survival_synthetic.py` | `outputs/synthetic/metric_survival.csv`, `.png` | Baseline metric ontology |
| `basis_change_invariance.py` | Which metrics ignore pure coordinate/gauge changes? | `python3 experiments/basis_change_invariance.py` | `outputs/basis_change/basis_change_invariance.csv`, `.png` | Gauge-freedom check |
| `gallery_size_mirage.py` | When does broad category agreement masquerade as exact instance agreement? | `python3 experiments/gallery_size_mirage.py` | `outputs/gallery_size_mirage/gallery_size_mirage.csv`, `.png` | Back-into-the-Cave companion |
| `local_vs_global.py` | Can local neighborhoods survive while global geometry changes, and vice versa? | `python3 experiments/local_vs_global.py` | `outputs/local_vs_global/local_vs_global.csv`, `.png` | Aristotelian local/global check |
| `functional_vs_geometric.py` | Can held-out task decodability agree while instance geometry diverges? | `python3 experiments/functional_vs_geometric.py` | `outputs/functional_vs_geometric/functional_vs_geometric.csv` | Decodability-vs-geometry control; not full functional equivalence |
| `spectral_vs_geometric.py` | Where do spectral and geometric metrics disagree under six transforms, raw and after a permutation-null calibration? | `python3 experiments/spectral_vs_geometric.py` | `outputs/spectral_vs_geometric/spectral_vs_geometric.{csv,png}` | Spectral-vs-geometric bundling + calibration ([notebook](../notebooks/03_micro_spectral.ipynb)) |
| `spectral_readability_control.py` | Can the same local periodic carrier be present but fail to support a stable global readout? | `python3 experiments/spectral_readability_control.py` | `outputs/spectral_readability_control/*` | Constructive Part 2 `present != readable` control |
| `prh_lite_pipeline.py` | Do image and caption features agree under geometric, local, spectral, behavioral, and calibrated metrics? | `python3 experiments/prh_lite_pipeline.py --dry-run` | `outputs/prh_lite/results.csv` | PRH-lite bridge to real embeddings |
| `real_embedding_smoke.py` | What do the metrics say about two supplied real embedding matrices/layer tensors? | `python3 experiments/real_embedding_smoke.py --x A.npy --y B.npy --calibrate --output outputs/real/pair.csv` | `outputs/real/*.csv` (default `outputs/real_embedding_smoke.csv`) | First-contact real-model utility |
| `plot_real_spectral_vs_geometric.py` | Does the synthetic spectral row-blindness finding replicate on real same-family pairs? | `python3 experiments/plot_real_spectral_vs_geometric.py` | `outputs/real/spectral_vs_geometric_real.png` | Real-model companion figure to `spectral_vs_geometric.py`; reads calibrated CSVs from `real_embedding_smoke.py --calibrate`, computes nothing itself |
| `aristotelian_crossmodal.py` | Does calibrated global agreement collapse while local agreement survives on independent image/text encoders? | `python3 experiments/aristotelian_crossmodal.py` | `outputs/aristotelian_crossmodal/*` | M3 reduced reproduction; not recovered |
| `multidimensional_calendar.py` | Do task-conditioned weekday/month states support duration-general circular probes beyond rank-1 and shuffled controls? | `python3 experiments/multidimensional_calendar.py` | `outputs/multidimensional_calendar/*` | µ3 reduced reproduction; recovered |
| `convergent_evolution_cross_family.py` | Do GPT-2 and Qwen share period-2/5/10 spectra and readable modulo structure? | `python3 experiments/convergent_evolution_cross_family.py` | `outputs/convergent_evolution/*` | µ7 reduced reproduction; recovered |
| `spikes_and_circles.py` | Do bare number/calendar tokens show periodic and ordered structure across Qwen sizes/layers? | `python3 experiments/spikes_and_circles.py` | `outputs/spikes_and_circles/*` | Supplemental diagnostic; no longer fills µ3 or µ7 |
| `helix_fit.py` | Do number embeddings lie on a generalized helix (linear axis + circles at 2/5/10/100)? | `python3 experiments/helix_fit.py` | `outputs/helix_fit/helix_fit.{csv,png}` | µ4 reduced reproduction; recovered geometry, no causal patching |
| `lrh_concept_directions.py` | Does whitening by unembedding covariance orthogonalize concept directions? | `python3 experiments/lrh_concept_directions.py` | `outputs/lrh_concept_directions/concept_orthogonality.{csv,png}` | µ1 reduced reproduction; recovered geometry |
| `categorical_geometry.py` | Are categories distinctively simplex-like, and are leave-one-child-out hierarchy offsets orthogonal? | `python3 experiments/categorical_geometry.py` | `outputs/categorical_geometry/categorical_geometry.{csv,png}` | µ2 reduced reproduction; mixed |
| `prh_capability_curve.py` | Does alignment grow with capability, and does the trend survive calibration? | `python3 experiments/prh_capability_curve.py` | `outputs/prh_capability/prh_capability.{csv,png}` | M1 reduced reproduction; mixed |
| `arithmetic_disguise.py` | Does base-10 structure during calendar arithmetic exceed a matched integer-only prompt? | `python3 experiments/arithmetic_disguise.py` | `outputs/arithmetic_disguise/arithmetic_disguise.{csv,png}` | µ5 reduced reproduction; not recovered |
| `othello_world_model.py` | Does Othello-GPT carry a board state a probe can read and an intervention can steer? | `python3 experiments/othello_world_model.py` | `outputs/othello_world_model/othello_world_model.{csv,png}` | µ6 reduced reproduction; recovered |
| `cave_real_gallery.py` | Does cross-modal kernel alignment collapse as the gallery grows? | `python3 experiments/cave_real_gallery.py` | `outputs/cave_real_gallery/cave_real_gallery.{csv,png}` | M2 reduced reproduction; recovered |
| `prh_benchmark_curve.py` | Does alignment track measured bits-per-byte capability rather than parameter count? | `python3 experiments/prh_benchmark_curve.py` | `outputs/prh_benchmark_curve/*` | M1 depth reproduction |
| `cave_depth_controls.py` | Do independent within-modality encoders stay more aligned, and does calibration generalize over a 2×2 grid? | `python3 experiments/cave_depth_controls.py` | `outputs/cave_depth_controls/*` | M2/M3 depth reproductions |
| `lrh_measurement_intervention.py` | Do language directions measure paired contexts and steer next-token logits? | `python3 experiments/lrh_measurement_intervention.py` | `outputs/lrh_measurement_intervention/*` | µ1 depth reproduction |
| `categorical_contextual_depth.py` | Do contextual GPT-2/Qwen categories pass hierarchy, distance, and equiangular simplex tests? | `python3 experiments/categorical_contextual_depth.py` | `outputs/categorical_contextual_depth/*` | µ2 depth reproduction |
| `sae_calendar_depth.py` | Do the released real-SAE clusters rediscover calendars and causally patch them? | `python3 experiments/sae_calendar_depth.py` | `outputs/sae_calendar_depth/*` | µ3 depth reproduction |
| `clock_arithmetic_patching.py` | Do Clock/base-10 subspace edits move counterfactual arithmetic logits? | `python3 experiments/clock_arithmetic_patching.py` | `outputs/clock_arithmetic_patching/*` | µ4/µ5 depth reproductions |
| `extract_open_model_embeddings.py` | Extract hidden-state features from open text models. | See `--help` | `.npy` layer or pooled tensors | Data-generation utility |
| `extract_vision_embeddings.py` | Extract DINOv2/CLIP-style image features. | See `--help` | `.npy` feature matrices | Data-generation utility |
| `list_recommended_models.py` | Show the curated model aliases and methodological notes. | `python3 experiments/list_recommended_models.py` | terminal table | Planning helper |

## The Invariant Ladder

Most experiments should say which rung they test:

| Rung | What survives? | Typical metrics/modules |
| --- | --- | --- |
| Coordinate | Exact axes/vectors | `paired_cosine` |
| Geometric | Distances, angles, Gram/covariance structure | `linear_cka`, `pairwise_distance_correlation`, future Procrustes |
| Local relational | Neighborhood membership/retrieval graph | `mutual_knn`, `self_retrieval_consistency` |
| Spectral | Eigenvalues, low-rank variance, graph harmonics | `spectral.py` |
| Behavioral | Retrieval/probe/downstream behavior | `behavior.py`, `probes.py` |
| Mechanistic | Circuits, causal interventions, decomposition | partial Othello intervention only |

The most useful result is often a disagreement between rungs.

## Adding A New Experiment

Before adding a script, write the question in one sentence:

> Which notion of sameness would this experiment separate?

Then keep the script self-contained:

- one CLI entry point;
- one CSV output;
- one PNG if the result is public-facing;
- one paragraph in this README;
- one entry in `scripts/results_manifest.py` if the result is public-facing.

Avoid infrastructure unless a concrete experiment needs it.
