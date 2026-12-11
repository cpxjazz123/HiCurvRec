# Issue #1066 contract — v28 post-hoc L3 calibration

## Scope

Implementation only for `stage2_RQ-VAE/TIGER_2018_graphrecip_v28_l3posthoc_rq`;
no Stage2/SID/Stage3/Stage4/R2 training.

## Frozen base

- v26 tree and v26 L1 signal retained; Phase 1 target `49c1d01c...` unchanged.
- No L3 bias during joint training. L1/L2 training path is v26 bitwise.

## Post-hoc L3 calibration

1. Start from the base model's tokens (L1,L2 fixed).
2. Group items by `(L1,L2)`; within each bucket compute a frozen-target centroid
   for each current L3 code (valid target rows only).
3. For each item with a valid graph-neighbour context `n_i`, choose the L3 code
   whose centroid is closest to `n_i`; switch only if the improvement exceeds
   `strength * current_distance`, `strength=0.1`.
4. Only L3 changes. Deterministic; no motif names/lookup; no checkpoint writes.
5. `strength=0` returns the v26 tokens bitwise.

## Checks

- target digest unchanged; L1/L2 prefixes unchanged; g=0 bitwise;
- deterministic repeated calibration; 5 mutation checks; 86 candidate tests; model 4/4;
- export-load smoke loads v26 checkpoint and applies the calibration.
