# Issue #1206 contract

## Mechanism definitions (only fusion changes)

For each valid item i and available view m in M_i, the existing motif view z_i^(m) is input-normalized as in v3, then projected:
`u_i^(m) = W_m Norm(z_i^(m))`.

### Mechanism A — per-view post-projection L2 normalization (G1 variants)

For every available view: `v_i^(m) = u_i^(m) / max(||u_i^(m)||_2, 1e-12)` (masked views remain zero).
The normalized projected vector `v_i^(m)` is used for both the attention scorer and weighted sum; the fused output is then unit-normalized exactly as in the original G.

### Mechanism B — residual adaptive fusion around uniform weights (G2 variants)

Given pure masked-softmax attention `a_i^(m)` over `M_i`, define with fixed `alpha=0.5`:
`w_i^(m) = (1-alpha)/|M_i| + alpha a_i^(m)` for `m in M_i`, and 0 otherwise.
Single available view has weight 1; no available view uses the existing invalid-row behavior.

## Pre-registered arms

| Spec | projection normalization | fusion weights | status |
|---|---|---|---|
| G_full | no | single view | reuse frozen result |
| G_uniform | no | uniform (frozen scorer) | reuse frozen result |
| G | no | adaptive | reuse frozen result |
| G1_uniform | yes | uniform (frozen scorer) | new formal run |
| G1 | yes | adaptive | new formal run |
| G2 | no | residual adaptive alpha=0.5 | new formal run |
| G1_G2 | yes | residual adaptive alpha=0.5 | new formal run |

## Frozen protocol

- Same canonical P4/K1,3/C4 views and exact hashes, same 3,087 training-support items, 4,763,241 off-diagonal pairs, same full-pair continuous JSD Pearson-correlation loss.
- 32-d unit-norm fused target; 500 epochs × 13 updates/epoch = 6,500 updates; AdamW lr=0.001, wd=0.0001, seed=42, gradient clip 1.0.
- No next-item ranking loss, no additional relation labels, no modality dropout, no changes to Stage3 RQ-VAE or Stage4 T5 hyperparameters.
- Stage3: 4-card, 1000 epochs, seed 42; Section-63 metrics written before reading Stage4 results.
- Stage4: 150 epochs, beam 20, deterministic, unified token layout vocab=791/EOS=790; check SID max token legality and report violations if any.
- Formal runs: one per arm; no test-driven tuning.

## Acceptance checklist

- C1: four new target specs implemented, deterministic repeat verified, old G/G_uniform/G_full unchanged.
- C2: unit tests cover masked/missing views, zero vectors, sum-to-one weights, output norm, finite gradients, alpha endpoints, frozen uniform scorer gradients, deterministic repeat.
- C3: full_view projection-normalization equivalence verified on the frozen full view (theory and empirical max error).
- C4: four Stage2 target artifacts, four Stage3 SID runs, four Stage4 T5 runs and per-sample Top-10 hit arrays exist.
- C5: Section-63 SID metrics, structure fidelity/attention/vector-norm/masking diagnostics, paired McNemar/bootstrap comparisons recorded.
- C6: unified report and machine-readable summary recorded; negative results retained; issue closed with evidence.

## Causal predictions

- H1 predicts G1/G1_uniform differ in actual per-view contribution from G/G_uniform and improve relation fidelity and/or R@10.
- H2 predicts G2/G1_G2 have attention close to uniform and improve over G if adaptive overfitting is causal.
- H0 predicts no systematic change in structure metrics or R@10 across the 2x2 arms.
