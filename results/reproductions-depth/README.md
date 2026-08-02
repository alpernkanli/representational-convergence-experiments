# Depth reproduction suite

These appendices close the named methodological gaps in the ten canonical
reproductions at the strongest finite local scale available. `Outcome` is
separate from completion; boundaries are retained rather than hidden.

| ID | Outcome | Completed method | Evidence | Residual boundary |
|---|---|---|---|---|
| M1 | mixed | Measured 1-bits/byte capability over four causal checkpoints. | measured-capability/calibrated-alignment rank rho=+0.54 (n=6 dependent pairs from 4 models, permutation p=0.30) | Local 6KB corpus, not 4M OpenWebText tokens; four checkpoints. |
| M2 | completed | Independent DINO-small/base and T5-small/base within-modality controls through gallery 1,500. | at gallery 1500: within vision=0.542, within text=0.645, cross small=0.162 | Flickr8k scale, not WIT-1M. |
| M3 | completed | K=200 calibration over a 2x2 vision-language encoder grid. | global survivors=8/8; local survivors=4/4 | One dataset and 256 calibration items, not the paper's 204 pairings. |
| µ1 | mixed | Authors' paired-context measurement plus semantic-direction steering. | mean paired accuracy=1.000; causal steering at block 14 moves queen−king by +0.953 at alpha=8 (monotone, control flat) and does not flip the prediction (-4.50); the unembedding-readout arm reports +15.217 and is a self-consistency check, not evidence | Qwen2.5 substitute for LLaMA-2; 16 paired words per language pair. |
| µ2 | mixed | Contextual states, second family, and spread/distance/equiangular polytope tests. | gpt2: hierarchy=False, polytope=True; qwen2.5-1.5b: hierarchy=True, polytope=False | Six WordNet parents per family. |
| µ3 | mixed | Search over the authors' 1,000 real SAE clusters and causal decoder-subspace patching. | paper cluster ranks=1,1; patch excess by strength: weekdays [0.5:-0.011, 1:-0.017, 2:+0.007, 4:-0.031], months [0.5:-0.006, 1:-0.014, 2:-0.036, 4:-0.041]; selection rule = max over strengths, uncorrected (weekdays=+0.007, months=-0.006) | Uses the released trained SAE; does not retrain it on 300M tokens. |
| µ4 | recovered | Clock/Fourier operand patching with a same-norm control. | mean structured-over-random patch excess=+0.150 | Qwen2.5 local analogue rather than the paper's full model/layer sweep. |
| µ5 | substitute only | Base-10 versus semantic calendar-offset patching. | Qwen causal-patch excess=-0.057; exact Llama run unavailable | Exact gated Llama-3.1-8B unavailable without HF authentication; Qwen2.5 substitute. |
| µ6 | recovered | Sequential live probe edits at layers 4, 5, and 6. | sequential intervention excess=+0.275 | 300 generated games and 120 edits, not the paper's scale. |
| µ7 | recovered | Six-checkpoint sweep spanning GPT-2, GPT-NeoX/Pythia, SmolLM2, Qwen2.5 and Qwen3.5. | 6 checkpoints; minimum spectral z=3.54 | Still smaller than the publication architecture census. |

Commands and exact result paths are in [`summary.csv`](summary.csv).
