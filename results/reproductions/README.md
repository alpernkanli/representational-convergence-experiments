# Ten reduced reproductions

Every row executes a central paper-linked method. `Outcome` records whether
this laptop-scale run recovered the reported pattern; it does not change the
artifact class. These are reduced reproductions, not publication-scale replications.

| ID | Paper | Outcome | Evidence |
|---|---|---|---|
| M1 | The Platonic Representation Hypothesis | **mixed** | all 4 cross-family pairs beat the null; calibrated capability rank correlation rho=+0.40, but family membership remains the dominant confound |
| M2 | Back into Plato's Cave | **recovered** | k=1 agreement fell 0.098->0.031 from gallery 32->1500; it remained above chance |
| M3 | An Aristotelian View of Representation Alignment | **not recovered** | global gated scores remained 0.316-0.384; local mutual-kNN remained 0.201 |
| µ1 | The Linear Representation Hypothesis and the Geometry of Large Language Models | **recovered** | mean &#124;off-diagonal&#124; fell 0.1275->0.0802 under causal whitening (random control 0.0158) |
| µ2 | The Geometry of Categorical and Hierarchical Concepts in Large Language Models | **mixed** | hierarchy &#124;cos&#124; 0.126 vs unrelated 0.389; simplex ratio 0.926 vs pooled 0.972 |
| µ3 | Not All Language Model Features Are One-Dimensionally Linear | **recovered** | best held-out circle R2 weekdays=0.971 (rank-1 0.493, null95 0.120), months=0.962 (rank-1 0.482, null95 0.097) |
| µ4 | Language Models Use Trigonometry to Do Addition | **recovered** | best helix/PCA share=0.844, z=54.9 vs shuffled control |
| µ5 | Arithmetic in the Wild: Llama Uses Base-10 Addition to Reason About Cyclic Concepts | **not recovered** | mean base-10 excess over matched integer control: months=-0.085, weekdays=-0.090 |
| µ6 | Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task | **recovered** | game-held-out probe=0.987 (baseline 0.537); best intervention excess=+0.183 |
| µ7 | Convergent Evolution of Number Representations in Language Models | **recovered** | both families recover periods 2/5/10; minimum spectral z=3.54, minimum probe-above-chance margin=0.468 |

Machine-readable commands, reductions, and result paths are in [`summary.csv`](summary.csv).
