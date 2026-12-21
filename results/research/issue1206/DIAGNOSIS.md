# Issue #1206 diagnosis (pre-implementation)

## Frozen issue and mode

- Issue: #1206 (RQ2 projection normalization and residual adaptive fusion; G1_uniform/G1/G2/G1_G2).
- `INFRA_MODE = FROZEN`: do not modify `tools/stage2_runtime/`, `tools/stage3_runtime/`, `tools/mcp_shared/`, `tools/stage2_identity/`, `assets/`, Stage3 trainer or admission rules. The mechanism lives in the Stage2 target-coordinate generator (currently `tools/stage5_runtime/target_worker.py`, the renamed target MCP) and candidate RQ-VAE tree bindings/tests.
- Frozen baselines: `G`, `G_uniform`, `G_full` targets/results under unified T5 layout 791/790 are reused, not modified.

## Observed phenomenon

On RQ2 continuous supervision under the same unified T5 token layout (vocab 791, EOS 790):

| Arm | fusion final corr loss | target effective rank | valid attention mean P4/K1,3/C4 | projection Frobenius norm P4/K1,3/C4 | Stage4 R@10 | Stage4 N@10 |
|---|---:|---:|---|---:|---:|---:|
| G_full | 0.67050 | 19.7386 | 1.0 (single view) | - | 0.099992 | 0.073619 |
| G_uniform | 0.55829 | 27.3148 | 0.3413 / 0.3411 / 0.3175 | 6.2636 / 5.7646 / 18.1451 | 0.101122 | 0.074553 |
| G | 0.52415 | 27.8543 | 0.2739 / 0.2416 / 0.4846 | 6.2162 / 8.3665 / 25.3057 | 0.097207 | 0.072641 |

G achieves the lowest training correlation loss among these arms yet its final Stage4 R@10 is 0.3916 pp below G_uniform (paired McNemar p=0.00137) and 0.2785 pp below G_full (p=0.0239). The attention weights and projection matrix norms co-vary substantially across views, but matrix Frobenius norms are not the actual per-item contribution: unnormalized projected vectors plus per-item attention weights jointly determine the fused direction, and direction cancellation makes the contribution non-additive.

## Competing hypotheses

- **H1 (projection scale / attention-scale interaction):** unnormalized per-view projected vectors allow scale differences (especially the large C4 projection norm) to dominate or distort the fused direction even when attention weights are moderate; per-view post-projection L2 normalization should remove scale dominance and improve both structure fidelity and recommendation.
- **H2 (adaptive attention overfitting / concentration):** explicit adaptive attention overfits the training JSD-correlation objective relative to uniform averaging; anchoring weights toward uniform (`w=(1-alpha)/M_i + alpha a`, alpha=0.5) should regularize the fusion and recover generalization.
- **H3 (both mechanisms):** projection normalization and residual uniform anchoring address distinct causes; G1_G2 should show the combined effect and interactions of G1 and G2.
- **H0 (null / unrelated):** neither mechanism materially changes representation quality or recommendation; observed G vs uniform gap is due to other factors (e.g., SID quantization/collision dynamics, fixed tokenization or finite-sample noise).

The unit-level probes below will verify mechanism semantics (normalization, masked weights, alpha endpoints), while existing manifests/records provide the pre-training evidence above. Final attribution uses the four pre-registered arms G1_uniform, G1, G2, G1_G2; no test-driven tuning.

## Mandatory six pre-training questions

1. **Problem to solve:** G's lower training correlation loss does not translate into better Stage4 recommendation than G_uniform/G_full.
2. **Evidence:** exact manifest/report values in the table; G vs G_uniform Stage4 paired McNemar p=0.00137; G attention/projection norms differ strongly across views; existing structure diagnostics show different effective ranks and held-out relation order.
3. **Why new mechanisms act on the cause:** H1 removes per-view projected scale before both scorer and weighted sum; H2 bounds adaptive weight deviation from equal weights around 0.5. Both preserve the same canonical views, supervision, loss, optimizer, and budgets.
4. **Substantive difference from prior failed attempts:** this is not a new loss, extra relation label, or ranking loss. It isolates two fusion-level mechanisms in a 2x2 design and includes the G1_uniform control to separate normalization from attention.
5. **Decision metrics:** target structure (effective rank, held-out relation fidelity, JSD neighbor overlap, SID Section-63 metrics), fusion diagnostics (weight entropy, max weight, actual per-view weighted vector norms, masking response), and pre-registered primary Stage4 R@10 with paired McNemar/bootstrap CIs vs G/G_uniform/G_full. R@10 is primary; all negative outcomes retained.
6. **Knowledge if negative:** identifies whether projection scale and/or adaptive weight deviation is causally responsible; if neither changes Stage4, rules out these fusion mechanisms and motivates SID-level or loss-level investigation rather than repeated tuning.

## Low-cost mechanism verification before formal training

- Unit tests for masked/missing views, zero vectors, sum-to-one weights, output norm, finite gradients, alpha=0/1 endpoints, frozen uniform scorer gradients, G/G_uniform regression and deterministic repeat.
- Analytical/empirical check that adding the same projection normalization to a single view (full graph) is mathematically equivalent to the final fusion unit normalization for nonzero projected vectors; record max absolute/cosine difference.
- No full formal training is duplicated or tuned from test results.

## Remaining uncertainty

Baseline G/G_uniform/G_full manifests do not store the trained fusion module parameters, only target coordinates and summary diagnostics; therefore post-hoc view masking on old baselines is unavailable without retraining (not allowed). New arms will store post-training decomposition and masking diagnostics. Root-cause attribution for the old G-vs-uniform gap is therefore prospective via G1/G2/G1_G2 controls plus the G1_uniform control.
