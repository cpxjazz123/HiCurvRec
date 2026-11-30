# Issue #345 — mechanism contract (frozen before implementation)

## The roles (pre-registered, from the 2018 training graph only)

The directed graph G from the same adjacent-event stream as the #344 counts (the consecutive
`history` pairs + `(history[-1], target)`; the train split only). For each item i the binary roles:

| role | definition | direction |
|---|---|---|
| `tri_out` | ∃ j, k: i→j, j→k, k→i (a directed 3-cycle through i) | out |
| `tri_mid` | ∃ j, k: j→i, i→k, k→j (the middle of the 3-cycle) | through |
| `chain_head` | ∃ j, k: i→j, j→k, i≠k, no i→k (the head of a 2-hop chain) | out |
| `chain_mid` | ∃ i, k: i→j, j→k (j's middle role), no i→k | through |
| `chain_tail` | ∃ i, j: i→j, j→k (the tail) | in |
| `common_pred` | ∃ x, y≠i: x→i, x→y (shares a predecessor) | in |
| `common_succ` | ∃ x, y≠i: i→x, y→x (shares a successor) | out |

- The support threshold: a role is a positive only if its count ≥ 1 **and** the item's undirected
  degree ≥ 2 (the structural minimum; the thresholds stratified by the degree and the item-frequency
  quartiles for the diagnostics, `ROLE_THRESHOLDS.json`).
- Missing topology = unobserved in the training-graph window (the labels are 0, never "negative
  evidence"); the positive rates and the coverage are recorded.
- The held-out diagnostics: an in-training temporal isolation — the last 10 % of each held-out
  user's sequence events are excluded from the graph used for the TRAINING labels; the held-out
  labels come from the full graph restricted to those events (the diagnostic only; never the
  training labels/weights/tuning).

## The head (Stage2-only)

- Input: the **cumulative quantised vector of L1+L2** = the sum of the first two levels' quantised
  (codebook) vectors, via the existing differentiable path (the STE). Not the pre-quantisation
  latent, not L3, not the item id/degree/adjacency.
- The head: `Linear(32, 64) -> ReLU -> Linear(64, 7)` (the 7 role logits); the multi-label BCE with
  the class-wise `pos_weight` = the negative/positive ratio (the frozen formula).
- The auxiliary coefficient: the same real-time cap as #342 — the auxiliary encoder gradient ≤ 10 %
  of the native encoder gradient; the near-zero native fallback; the coefficient zero must leave
  the baseline loss/gradients bit-identical.
- The codebook update rule (the EMA/Sinkhorn-free `vq` path and the native quantisation loss)
  unchanged; the head's gradient reaches the L1/L2 codebook embeddings through the STE, so the
  codebook update rule is checked to be untouched (the native loss path unchanged, the STE grads
  only additive).
- The head, the labels and the thresholds are training-only; inference/SID export unchanged.

## Tests

The role hand-computation on a hand-built 4-node graph; the L1+L2-only input (perturbing the L3
codes changes nothing); the shape checks; the isolation (the valid/test never read; the held-out
users excluded from the training graph); the zero-coefficient native loss/gradient identity; the
target directional intervention (raising a role's target raises its logit's gradient); the actual
gradient paths (the encoder + the L1/L2 codebooks + the head; the L3 codebook untouched by the
head); the mutation suite (>= 5: the input switched to the pre-quant latent, the L3 included, the
pos_weight dropped, the cap removed, the label threshold ignored).
