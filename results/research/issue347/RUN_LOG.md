# Issue #347 — RUN_LOG

## Frozen identity

- issue #347, "Stage2–Stage3: fuse original and triangle-supernode GGNNs before quantization (MSERS-inspired)"
- body sha256 `ea923085f29343202781f941e19e38f93425ddafea513cd58da7c4672e8d6b91`, 1,030 chars
- frozen at 2026-11-30.

## INFRA_MODE = FROZEN

Only the candidate mechanism + its tests; the frozen baseline/framework/Stage3 entry/assets read-only.
The augmented-graph supernode data is mechanism data under `results/research/issue347/`.

## Training decision: REQUIRED

One candidate (the frozen beh_rq protocol + the only added dual-graph GGNN before the quantiser),
2018, seed 42, 1000 epochs; the only formal control = the archived beh_rq/dcb (R2 123); no baseline
retraining, no extra training groups (the read-only supernode-off intervention is not a group).

## Acceptance checklist

| id | requirement |
|---|---|
| C1 | The original item behaviour graph from the 2018 training interactions only (the direction and weights kept); the augmented graph = the original + one supernode per pre-fixed-rule closed triangle, bidirectional to the three members; the dedup rule and the neighbour sampling budget fixed before the construction |
| C2 | The same pre-quantisation item vector enters two GGNNs: the original branch aggregates along the behaviour edges; the augmented branch receives both the original edges and the supernode messages (≥1 item→supernode→item propagation); the two outputs are concatenated, projected to the original quantisation dimension, added as a residual to the original item vector, then the RQ-VAE; only the real items get SIDs, the supernodes are propagation-only |
| C3 | The native behaviour positives/negatives, the loss, the codebook updates, the SID export and the Sinkhorn assignment cost kept; only the dual-graph encoding added; no #346 triangle-completion loss; the validation/test behaviour never used in the construction |
| C4 | Pre-training: the hand-computed small graph (the supernode connections, message passing, direction, shapes, both branches' gradients) |
| C5 | After export, the reload on the same checkpoint with the supernode messages switched off (read-only) — the affected items' quantisation inputs/SID changes recorded; the model/SID hashes, the P/N/C, the codebook occupancy, the collision; the triangle members vs the frequency/degree-matched items' L1/L2 prefix sharing |
| C6 | Stage3 on the same SID, the frozen 2018 protocol, seed 42; the per-user paired R@10 vs the archived baseline and its 95 % CI |
| C7 | The stepwise beam history (the correct L1 retention, the L2/L3 survival given the correct prefix, the first drop, the full SID, the Top-10); the Stage2 structure metrics + the Stage3 decode history explain the gain/loss as the basis for the next experiment |
| C8 | Report the mechanism implementation, the activation and the recommendation separately; the comparison is for the whole dual-graph encoding, not attributable to the supernodes/extra GGNN params/curvature |

## Infra checkpoints

1. Start: archive the #345 tree per §1.0a, then copy the frozen baseline.
2. Pre-dispatch: the pretraining gate.
3. Pre-close: the final comparison.
