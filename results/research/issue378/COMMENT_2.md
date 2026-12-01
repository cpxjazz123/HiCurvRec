## Root-cause diagnosis and six pre-training answers

`results/research/issue378/DIAGNOSIS.md`, `HYPOTHESES.json`.

Observed (recomputed from the exported SIDs):

| run | L1/L2/L3 codes | max L1 bucket | triple collision |
|---|---|---:|---:|
| R2 123 `beh_rq` | 172/250/256 | 283 | 0.0464 |
| R2 159 `hop2diff_rq` | 23/112/245 | 3,939 | 0.3873 |
| #376 `finehop_rq` | 16/69/87 | 3,049 | 0.8474 |

The issue's R2 159 first-dropout report (L1/L2/L3 = 4/13,789/7,856; 28.44% L3 retention after L2) is
treated as the issue author's measurement; the local DDP4 shards cannot reproduce that exact counter, so the
causal direction is marked **INCONCLUSIVE**, not proven.

Competing explanations are recorded: H378-A (co-assignment supervision concentrates the codebook),
H378-B (Sinkhorn/weight schedule does it), H378-C (fine-prefix beam competition dominates), H378-D (null:
Stage3 capacity dominates). The new mechanism acts on A/B and is designed to separate occupancy from recall.

Six answers: (1) provide a discriminative item-level signal without a same-code reward; (2) the occupancy
profiles and the #376 collision gate are the evidence, with causality still uncertain; (3) a fixed per-item
coordinate target has no pairwise/neighbour-sharing term and the 0.02 cap bounds interference; (4) no
behaviour pairs, no diffusion-KL, fixed target, hard-quantized STE readout, head discarded from export;
(5) coverage, per-level unique/max bucket, collision, gradient checks, Stage3 R@10; (6) if occupancy recovers
but R@10 does not, H378-C/D gain; if occupancy collapses, H378-B gains.
