# v62 hypothesis - prefix-anchored L3 curvature diffusion (PAD)

## 0. Status and boundary

This is a **Stage-2-only hypothesis submission**, not a training run and not a
mechanism implementation. It is written to satisfy the six admission conditions
in `results/research/issue1165/NEXT_HYPOTHESIS_GATE.md`. `v61_l3diff_frozen12`
and its curvature route remain frozen; no Stage2/SID/Stage3/Stage4/R2 run was
started while preparing this document.

## 1. Observation to explain

`v61` froze the Phase-1 L1 and L2 SID columns bitwise (`0/9,922` mismatches)
and changed only the L3 target. Nevertheless, Stage3 first-hop L1 fell from
`11,604` to `9,411` (`-2,193`), while L3|L2 rose from `0.747053` to
`0.936862`. L1/L2 token tables being equal at the final export does not imply
that the Stage3 training stream is equal.

## 2. Token-level causal explanation (falsifiable)

For each item `i`, Stage3 receives the four-token sequence

`sid_i = (L1_i, L2_i, L3_i, L4_i)`.

Changing only `L3_i` changes every occurrence of item `i` in a user history:
the encoder state at that history position changes, and the decoder receives a
different teacher token at the L3 position. These two effects share the T5
token embeddings, transformer blocks and decoder output head with the first-hop
prediction. Therefore L1 can move even when the L1 label table is frozen.

The **dominant exposure** is not uniform. Items with high visible-graph degree
occur in many histories and in many target sequences. When `v61` changed their
L3 token, it changed a large fraction of the Stage3 training stream; gradient
updates from those sequences shifted the shared prefix parameters. Tail items
occur rarely, so their L3 changes cannot by themselves account for a large L1
shift.

**v62 hypothesis:** if all high-exposure items are **prefix-anchored** to their
Phase-1 L1/L2/L3/L4 sequence, and the curvature diffusion changes the L3
target only on the low-exposure tail, then the Stage3 first-hop distribution is
protected by the anchored majority of the training stream. The tail still
receives a graph-derived L3 signal, so this is not a no-op.

This explanation makes a clear distinction from the v61 premise: v61 assumed
that freezing the exported L1/L2 columns was sufficient. v62 instead freezes
the **complete Stage3 token sequence** of the high-exposure items, not merely
two columns.

## 3. Anchored set A (fixed by visible data, no tuning)

Let `d_i >= 0` be the degree of item `i` in the canonical **visible** undirected
graph (training partition only). Sort item ids by `(d_i, i)` descending. Let
`A` be the smallest prefix of this order whose degree mass reaches at least
80% of the total degree mass:

`sum_{i in A} d_i >= 0.80 * sum_i d_i`.

If the total degree mass is zero, `A` is empty (and the diffusion is also at
its zero-flow point). Ties are resolved by item id, so `A` is deterministic and
uses no validation/test or future interactions.

The 80% coverage is a fixed design constant, not a value selected by looking at
Stage3 results. No threshold, rank, temperature, curvature scale or target
norm is tuned after seeing a metric.

## 4. Target and export construction

Start from the frozen Phase-1 L3 target `T0` and the v61 graph operator
`H_t(kappa)`. Define

`D = H_t(kappa) - H_t(0)`,
`T_kappa = T0 + D T0`.

Then anchor the high-exposure rows:

`T_v62[i] = T0[i]` if `i in A`,
`T_v62[i] = T_kappa[i]` otherwise.

The trainer keeps the native Sinkhorn assignment and its cost matrix
byte-identical. There is no additive curvature term in the assignment cost.
Only the L3 target rows for non-anchor items differ from Phase 1. L1 and L2
codebooks and assignments remain frozen.

The export applies the same anchor mask to the hard L3 token: anchor rows must
equal the Phase-1 L3 token **and** the Phase-1 fourth collision field bitwise;
non-anchor rows use the native L3 assignment. This is an export-level
prefix-anchor constraint, not a Stage3 rerank or postprocess.

## 5. Operator and zero-flow identity

Use the audited v61 signed weights and closed normalization:

`w_e = exp(-eta * kappa_e)`,
`eta = 0` if `ptp(kappa) <= 1e-15` or `mean_e(|kappa_e|) = 0`,
otherwise `eta = 1 / mean_e(|kappa_e|)`.

`L(kappa) = I - D_w^{-1/2} W D_w^{-1/2}`,
`t = 1 / lambda_max(L(0))` (fixed `eigsh`, `k=1`, `which='LM'`,
`tol=1e-10`; `t=0` if `lambda_max <= 0`),
`H_t(kappa) = exp(-t L(kappa))` by the fixed Chebyshev/`expm_multiply`
implementation (`K=64`, `tol=1e-10`).

Zero-flow cases (`eta=0`, all `kappa=0`, or all `kappa=c` with a constant `c`)
must satisfy, by `array_equal`:

- `T_kappa == T0`;
- `T_v62 == T0`;
- every complete SID sequence equals Phase 1, including the fourth field;
- anchor selection does not change the result.

The anchor mask is applied only after the target is built, so it cannot break
the zero-flow identity.

## 6. Why this addresses the observed root cause

| v61 failure signal | v62 causal lever |
|---|---|
| L1/L2 columns frozen but Stage3 L1 collapses | The complete sequences of high-degree items are frozen, not just two columns |
| v61 changed L3 for all 9,922 items | v62 changes L3 only on the low-exposure tail |
| Shared T5 parameters drifted through L3 exposure | The dominant training-stream exposure is removed |
| L3|L2 improved but full lost | Tail-only change leaves open the possibility of a smaller, non-prefix-destructive L3 gain |

If v62 still loses L1 after the dominant items are bitwise anchored, the
token-level explanation above is false: shared-parameter interference from the
tail or another coupling dominates. That is a useful, pre-registered negative
result, not a reason to tune the 80% constant.

## 7. Pre-registered Stage3 falsifier

Run one deterministic Stage3 under the frozen protocol; no seed sweep, no
early-stop change, no rerank, no inference postprocess. Relative to Phase 1
single-card `L1 = 11,604`, `full = 2,136`:

- `PASS`: `L1 >= 11,604` **and** `full > 2,136`;
- `PREFIX_GUARD_PASS_BUT_NO_GAIN`: `L1 >= 11,604` and `full <= 2,136`;
- `V62_PREFIX_LEAK`: `L1 < 11,604`; reject the causal hypothesis.

`COUNT_ONLY` runs are permanently `ATTRIBUTION_UNDERPOWERED` for per-query
attribution; any attribution channel must be pre-authorized before launch and
must not be added after seeing the result.

## 8. Six pre-training questions

1. **Which problem?** The v61 L3-only target changed the Stage3 token stream for
   high-exposure items and collapsed first-hop L1 despite frozen L1/L2 columns.
2. **Evidence?** v61 G1 `0/9,922`, G2 L1/L2 Jaccard `1.0`, and Stage3
   `L1 = 9,411 < 11,604`; this is the `V61_PREFIX_LEAK` evidence.
3. **Why should v62 work?** It removes the dominant L3 exposure by anchoring the
   complete SID sequences of items covering 80% of visible degree mass; only
   low-exposure tail items receive the diffusion target.
4. **Difference from v61?** v61 changed all L3 rows and assumed two frozen
   columns were sufficient; v62 freezes complete high-exposure sequences and
   applies a deterministic anchor mask.
5. **Metric?** L1 hits, full hits, L2|L1 and L3|L2 under the frozen Stage3
   protocol; L1 is the prefix guard.
6. **If it fails?** If L1 falls, shared-parameter interference from the tail
   dominates and the anchor hypothesis is refuted; if L1 holds but full does
   not improve, tail-only curvature has insufficient signal. Neither outcome
   permits tuning the 80% constant or rerunning the same mechanism.

## 9. Runtime and scope boundary

- Stage 2 only; no Stage3 rerank, postprocess or inference-time change.
- No candidate tree, no target build, no training and no SID export in this
  issue. A future implementation issue must create a fresh candidate from the
  frozen baseline and run the existing four checks.
- No v61 rerun, no v61 tuning, no Stage4/R2, no seed sweep.
- `v61` and the existing curvature route remain frozen.
