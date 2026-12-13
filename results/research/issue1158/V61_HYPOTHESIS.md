# v61 hypothesis - L3-only curvature assignment with frozen L1/L2 prefixes

## 1. Hypothesis

A pure Stage-2 change that confines graph-curvature reweighting to the **third
codebook assignment** can change L3 exposure without moving the Phase-1 L1/L2
SID prefixes. The target is the observed structural trade-off: prior v60 runs
gained `L3|L2` but lost `L1` because they changed L2 codes; v61 tests whether the
same L3-directed curvature signal can be applied after L1/L2 are frozen.

**Hypothesis:** `v61_l3curv_frozen12` increases exact full hits relative to
Phase 1 (`2,136`) while keeping L1/L2 token tables bit-identical; if L1/L2 move,
or L1 hits fall, the hypothesis is rejected.

## 2. Zero-flow identity and execution boundary

- Start from the frozen Phase-1 `TIGER_2018_graphrecip_k64_base_rq`, not from a
  v60 candidate and not from `_archive`.
- Freeze the L1 and L2 codebooks and assignments to the Phase-1 values.
- Only the L3 residual encoder / L3 codebook assignment cost is trained.
- `lambda=0` must reproduce the Phase-1 L3 assignment and SID bitwise.
- Framework/launcher, GPU layout, result directory, SID export, and DDP remain
  framework-owned; changes are limited to `stage2_RQ-VAE` mechanism code and its
  tests. No Stage3 changes.

## 3. G1 double-prefix freeze design

For all 9,922 items:

- `sid_new[i][0] == phase1_sid[i][0]`, mismatches `0/9,922`;
- `sid_new[i][1] == phase1_sid[i][1]`, mismatches `0/9,922`;
- only `sid_new[i][2]` may change; the exported fourth field is the existing
  collision counter and is not a semantic code.

The implementation must call the offline `results/research/issue1158/g1_check.py`
on the final `item_sids.json` before any Stage3 request. A nonzero column-1 or
column-2 mismatch is a hard rejection, not a warning.

## 4. G2 exposure

Report Jaccard similarity of the L1/L2/L3 token distributions:

- expected L1 Jaccard = `1.0`;
- expected L2 Jaccard = `1.0`;
- L3 Jaccard is measured and recorded; it must be below `1.0` if the mechanism
  is active, and must return `1.0` at `lambda=0`.

## 5. G3 attribution channel

This hypothesis is attribution-capable only if a per-query prediction dump is
authorized before Stage3. `GENREC_COUNT_ONLY=1` is insufficient for pure-query
half-split and must be labeled `ATTRIBUTION_UNDERPOWERED`; the merged gate may
still be reported. A future v61 run must choose one channel **before** launch,
not after seeing results.

## 6. G4 structural trade-off explanation

The archived full runs show `L3|L2` up by `+0.0405..+0.1094` and L1 down on 8/8
full runs. Mechanistic account:

- v60 modified L2 assignments; a changed L2 token changes the next-token target
  sequence seen by the T5 decoder and its beam scores, so a local L3 gain can
  redistribute the first-hop beam (`L1 -1,194` in v60g).
- v61 changes no L1/L2 token, so the first-hop vocabulary and upper-prefix
  targets are identical; only the L3 continuation and exact-match tail can move.
- The predicted signature is therefore **L1/L2 unchanged, L3|L2 up, full
  improved or neutral**; a v61 L1 decrease falsifies the design claim.

## 7. Cost definition (pre-registered, no tuning)

Within each frozen L2 bucket, use the curvature-weighted L3 assignment cost

`C_ij = ||r_i - e_j||^2 + lambda * phi_ij`

where `phi_ij` is the mean absolute graph-curvature difference between item `i`
and the members of L3 code `j` in the same L2 bucket, normalized by the mean
finite curvature magnitude; `lambda` is a fixed constant chosen from the
normalization (not selected by validation/test outcomes). Sinkhorn balancing is
retained; only the L3 cost matrix is changed. No motif name, per-motif branch,
or lookup table is allowed.

### 7.1 Explicit normalized cost and fixed constants

For item `i` with frozen L1/L2 codes `(a_i,b_i)`:

- `r_i = z_i - e_{a_i} - e_{b_i}` (frozen Phase-1 encoder/codes).
- `kappa_i = (1/|N_i|) sum_{j in N_i} kappa_ij` from the frozen behavior graph;
  empty neighborhoods use `kappa_i=0`.
- `u_i = kappa_i / sqrt(mean_valid(kappa^2) + 1e-12)`.
- `s_c = mean_{i: l3_i=c} u_i` initialized from the Phase-1 L3 assignment.
- `phi_ic = 1 - <u_i,s_c> / (||u_i|| ||s_c|| + 1e-12)`.
- `C_ic = ||r_i - e_c||^2 + lambda * phi_ic`.
- `lambda = 1 / (mean_valid(|u_i|) + 1e-12)` (fixed from the frozen graph, no
  validation/test selection).
- Keep the baseline Sinkhorn assignment (`epsilon=0.003`, `iters=50`) and change
  only the L3 cost matrix; no argmin replacement.

At `lambda=0`, `phi` is multiplied by zero and the cost/initialization reduce to
the Phase-1 L3 assignment bitwise.

## 8. Falsifiable predictions

1. G1: L1/L2 mismatches `0/9,922`.
2. G2: L1/L2 Jaccard `1.0`.
3. Stage3 full `> 2,136` with L1 hits `>= 11,604`.
4. If L1 hits `< 11,604`, reject as `V61_PREFIX_LEAK` even if full improves.

## 9. Scope

This document is a hypothesis only. It does not create a training directory,
start Stage2/SID/Stage3/Stage4/R2, rerank Stage3, or tune parameters.
