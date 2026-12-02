# Issue #460 contract

- Mode: `FROZEN` — issue specifies one candidate mechanism and code acceptance
  only; no analysis, training, Stage2/Stage3, or report task.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphcore_rq`, copied from
  `baseline/TIGER_2018_graphcoord_rq` (`0e17b4c1a`).
- Mechanism: L2 residual assignment cost gets an item×code
  `eta*(role_i - rolebar_k)^2` term from k-core shell roles; `eta=0.01`.
- Preserve: GraphCoord, L1 argmin, L3 Sinkhorn/argmax, budgets, collision
  extension, export semantics.
- Forbidden: baseline/assets changes, training, new hyperparameters/seeds.

## Target and falsifiable predictions

L2 is the largest absolute loss point (3515 first-drop rows; conditional
L2|L1=0.4622). Prediction: k-core role carries non-degree information, and a
nonzero item×code bias changes L2 hard choices with finite gradients while
zero-eta matches the baseline exactly. This issue does not claim Recall.

## Acceptance

Known P4/K4/K1,3/isolated cores; degree-independent role diagnostics; zero-eta
bitwise baseline for L2 cost/tokens/SID; nonzero L2 choice change with finite
gradients; masked/zero-mass finite; L1/L3 mechanism paths untouched; four-rank
DDP; export statistics use the #458 unbiased path.
