# v61 hypothesis - L3 curvature-diffusion target with frozen L1/L2

## 1. Hypothesis

A pure Stage-2 change that moves graph curvature out of code selection and into
an **L3 target diffusion operator** can change L3 exposure without moving the
Phase-1 L1/L2 SID prefixes.

**Hypothesis:** `v61_l3diff_frozen12` increases exact full hits relative to
Phase 1 (`2,136`) while keeping L1/L2 token tables bit-identical. If L1/L2 move,
or L1 hits fall, the hypothesis is rejected.

## 2. Zero-flow identity

Let `T0` be the frozen Phase-1 L3 target array and let `H_t(kappa)` be the
curvature-weighted diffusion operator below. The candidate target is

`T_kappa = T0 + (H_t(kappa) - H_t(0)) T0`.

The following must hold **by construction and by an `array_equal` test**:

- `eta = 0` -> all edge weights are 1 -> `H_t(kappa) = H_t(0)` -> `T_kappa = T0`;
- all `kappa_e = 0` -> `eta = 0` by the normalization below -> `T_kappa = T0`;
- all `kappa_e = c` with the same constant -> the normalized Laplacian equals
  the unweighted one -> `T_kappa = T0`.

In every zero-flow case the complete SID (L1, L2, L3, collision counter) must be
bitwise identical to Phase 1. This is an `array_equal` assertion, not a tolerance
comparison.

## 3. G1 double-prefix freeze design

For all 9,922 items:

- `sid_new[i][0] == phase1_sid[i][0]`, mismatches `0/9,922`;
- `sid_new[i][1] == phase1_sid[i][1]`, mismatches `0/9,922`;
- only `sid_new[i][2]` may change; the fourth field is the existing collision
  counter, not a semantic code.

The final export must be checked with
`results/research/issue1158/g1_check.py` before any Stage3 request. The v60g
control has `col1=0`, `col2=7,127`, `pass=false`; v61 is designed for
`col1=0`, `col2=0`.

## 4. G2 exposure

Report Jaccard similarity of the L1/L2/L3 token distributions:

- L1 Jaccard = `1.0`;
- L2 Jaccard = `1.0`;
- L3 Jaccard is measured and recorded; it must be `< 1.0` when the curvature
  operator is active, and exactly `1.0` at zero flow.

## 5. G3 attribution channel

Any attribution run must authorize a per-query prediction dump before Stage3.
`GENREC_COUNT_ONLY=1` has no predictions and is permanently
`ATTRIBUTION_UNDERPOWERED` for pure-query half-split; only the merged gate may be
reported. The channel choice is made before launch, never after seeing results.

## 6. G4 structural trade-off explanation

The archived 8/8 full runs show `L3|L2` up (`+0.0405..+0.1094`) and L1 down.
The mechanistic account is:

- v60 changed L2 assignments; a changed L2 token changes the next-token target
  sequence and beam scores, so a local L3 gain can redistribute the first-hop
  beam (`L1 -1,194` in v60g).
- v61 freezes L1/L2 assignments and changes only the **L3 target** through a
  target-level diffusion; the first-hop vocabulary/targets are unchanged. The
  predicted signature is L1/L2 unchanged, L3|L2 up, full improved or neutral.
- Falsifier: any L1 hits decrease below `11,604` is `V61_PREFIX_LEAK`, even if
  full improves.

## 7. Stage-2 L3 diffusion target (closed form, no selection-distance term)

**Forbidden:** any additive curvature term in the L3 assignment cost, including
a distance-plus-curvature expression. The native Sinkhorn assignment and its
cost matrix are byte-identical; no `model/*.py` change is made in this issue.

### 7.1 Graph weights and curvature normalization

On the frozen visible item graph with edge curvatures `kappa_e`:

`w_e = exp(-eta * kappa_e)` (signed monotonic weight; issue #1162),

`eta = 0` if `max(kappa_e) - min(kappa_e) <= 1e-15` (all curvatures are the
same constant) or `mean_e(|kappa_e|) = 0`; otherwise
`eta = 1 / mean_e(|kappa_e|)`..

This signed monotonic form is the issue #1162/#1165 audited form; it keeps
the Spearman degree confound below 0.3. This is a closed normalization, not a
tuned value. `eta=0` and all-zero curvature both give `w_e=1`. The `ptp <= 1e-15` branch makes the all-constant
case (`kappa_e=c`, including `c=0`) an exact `w_e=1` zero-flow anchor rather
than a floating-point cancellation.

### 7.2 Laplacians and diffusion time

Let `W = diag(w_e)` and `D = diag(sum_e w_e)`. Define

`L(kappa) = I - D^{-1/2} W D^{-1/2}`,

and let `L(0)` be the same expression with `w_e=1`. Define

`t = 1 / lambda_max(L(0))`,

with `lambda_max` computed by a fixed `eigsh(L(0), k=1, which='LM',
tol=1e-10)` call. If `lambda_max <= 0` (empty graph), set `t=0`; then
`H_t(kappa)=H_t(0)=I` and `T_kappa=T0`. This fixes the diffusion time from the
graph spectrum; no validation/test selection is allowed.

### 7.3 Target

`H_t(kappa) = exp(-t L(kappa))`, `H_t(0) = exp(-t L(0))`.

`T_kappa = T0 + (H_t(kappa) - H_t(0)) T0`.

`T0` is the frozen Phase-1 L3 target. The heat kernels are applied by a fixed
Chebyshev/`expm_multiply` implementation with `K=64` and tolerance `1e-10`; the
iteration count is fixed, not tuned. The result is a **target array**, never an
assignment-cost addend. The trainer's L3 assignment remains the native Sinkhorn
rule with the original cost matrix.

### 7.4 Execution boundary

- Start from the frozen Phase-1 `TIGER_2018_graphrecip_k64_base_rq`.
- Freeze L1/L2 codebooks and assignments; only the L3 residual target/encoder
  path may change.
- Framework, launcher, GPU layout, result directory, SID export and DDP are
  framework-owned.
- `model/*.py` must remain byte-identical; no Stage3 change.

## 8. Falsifiable predictions

1. G1: L1/L2 mismatches `0/9,922`.
2. G2: L1/L2 Jaccard `1.0`.
3. Zero flow (`eta=0` or all `kappa=0`): `T_kappa` and all SID columns are
   `array_equal` to Phase 1.
4. Stage3 full `> 2,136` with L1 hits `>= 11,604`.
5. Any L1 hits `< 11,604` is `V61_PREFIX_LEAK` and rejects the hypothesis.

## 9. Scope

This is a hypothesis only. It does not create a training directory, start
Stage2/SID/Stage3/Stage4/R2, rerank Stage3, or tune parameters.
