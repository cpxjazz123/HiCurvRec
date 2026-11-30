# Issue #345 — RUN_LOG

## Frozen identity

- issue #345, "Stage2–Stage3: predict local behavior-graph roles from the first two quantized levels"
- body sha256 `0ad480aef377e2c43a2e61f559cdc6210c52d6ced4cb4946f2ade37cb586e63e`, 1,265 chars
- frozen at 2026-11-30.

## INFRA_MODE = FROZEN

Only the candidate mechanism + its tests; the frozen baseline, the framework, the Stage3 entry and
the assets are read-only. The role labels/held-out diagnostics are mechanism data under
`results/research/issue345/`.

## Training decision: REQUIRED

One candidate (the frozen beh_rq protocol + the sole multi-label role auxiliary), 2018, seed 42,
1000 epochs; the formal control = the archived beh_rq/dcb (R2 123, SID `a4aae887…`), reused, never
retrained; no permutations or ablation arms.

## Acceptance checklist

| id | requirement |
|---|---|
| C1 | From the frozen beh_rq/dcb protocol, inherit the native positives/negatives, the contrast loss, the quantisation/reconstruction, the codebook updates, the SID export and the Sinkhorn; add exactly one Stage2 multi-label auxiliary |
| C2 | The head's sole input = the cumulative quantised vector of L1+L2 via the existing differentiable quantisation path; no pre-quantisation representation, no L3, no item ID/degree/adjacency shortcuts; the head is Stage2-only; no #342/#343 midpoint or #344 soft-transition terms |
| C3 | The targets only from the 2018 training graph; the pre-registered role definitions/directions/support thresholds/missing handling; thresholds stratified by the training-graph item frequency and the node degree; the missing topology = merely unobserved in the graph window |
| C4 | The held-out role diagnostics from an in-training temporal isolation; the valid/test behaviour never enters the training labels/weights/tuning |
| C5 | The fixed multi-label loss, the gradient routing, the auxiliary Encoder gradient cap; the codebook-update rule unchanged |
| C6 | Pre-training: the role hand-computation, the shapes, the L1+L2-unique-input check, the data isolation, the zero-coefficient baseline loss/gradient identity, the target directional intervention and the actual gradients |
| C7 | Training records: the auxiliary gradients, the codebook occupancy, the quantisation error, the collisions |
| C8 | Post-training: the reload, the activation, the read-only intervention, the SID hash, the non-degeneracy; the held-out per-role AUPRC stratified by degree/popularity + the training-statistic reference, the coverage, the positive rates; the #277 P/N/C and the layer retention; if the baseline lacks the same head, no head retraining — the candidate's head results are not evidence over the baseline |
| C9 | Stage3 frozen 2018 protocol, seed 42 after admission; the candidate/baseline SID/prediction/decoding binding and comparability; the primary = the user-paired test R@10 vs the baseline, 95 % CI lower bound > 0; the per-sample predictions/stepwise beam; the L1 rank/beam, the L2/L3 conditional survival, the first drop, the full SID, the item Top-10; the L2 common sample |
| C10 | Close implementation/activation/topological readability/downstream effect separately; the topology diagnostics never substitute the formal recall |

## Infra checkpoints

1. Start: archive the #344 tree per §1.0a, then copy the frozen baseline.
2. Pre-dispatch: the pretraining gate.
3. Pre-close: the final comparison.

## Pre-dispatch gate

- The roles: `roles_345.npz` (the train sha `813b24be…`; 7 roles; the stratified thresholds = the
  within-stratum median of the non-zero counts, at least 1; the positives 39.2 % (tri) / ~50 %
  (chain/common); the degree ≥ 2 structural guard; the held-out 5,630 items from the 10 % held-out
  users; the valid/test splits never read).
- The tests: 10/10 pass — the hand-computed cycle roles, the L1+L2-only input (the L3 codebook
  perturbation changes nothing; the input differs from the pre-quantisation latent), the zero
  coefficient, the actual gradient paths (the encoder and the head; the codebooks and the decoder
  untouched), the stratified thresholds, the degree guard; 5 mutations each caught by the named
  assertion (`MUTATIONS_345.md`).
