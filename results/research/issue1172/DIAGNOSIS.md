# Issue #1172 diagnosis: why v62's 155 target rows coincide with a 1,240 L1 drop

**Mode:** FROZEN. **No training, Stage2, Stage3, Stage4 or R2 is authorized or run.**
All figures are read-only recomputations from the archived Phase-1/v62 artifacts in
`LEAK_EVIDENCE.json`.

## Phenomenon

v62 moved only `155/9,922` L3 target rows (`1.56%` of items), all in the
low-graph-degree tail; zero anchor rows moved. Yet its exported SID changes
`5,586` L3 codes (`56.30%` of items) and Stage3 loses `1,240` first-hop hits
(`11,604 -> 10,364`). The target-row count is therefore not the perturbation
seen by Stage3.

## Measurements

| quantity | value | source |
|---|---:|---|
| Phase-1/v62 target rows moved | `155` | target arrays |
| anchor rows moved | `0` | target arrays |
| tail relative target norm | `0.0556996587` | v62 identity |
| L1/L2 SID changes | `0 / 0` | `item_sids.json` |
| L3 SID changes | `5,586` (`56.30%`) | `item_sids.json` |
| L4 SID changes | `786` | `item_sids.json` |
| L3 token-histogram L1 distance | `6,382` | `item_sids.json` |
| `(L1,L2)` prefix cells | `6,171` | Phase-1 SID |
| cells whose L3 multiset changed | `4,071` (`65.97%`) | `item_sids.json` |
| changed-L3 items' Stage3 target events | `23,086 / 131,837` (`17.51%`) | `train.parquet` |
| direct 155 items' Stage3 target events | `873 / 131,837` (`0.66%`) | `train.parquet` |
| rebalanced-only items' target events | `22,213 / 131,837` (`16.85%`) | `train.parquet` |
| Phase-1 target effective rank / top-8 energy | `31.832 / 0.2591` | target SVD |
| v62 target effective rank / top-8 energy | `31.828 / 0.2618` | target SVD |

## Competing explanations

| id | explanation | status | evidence / boundary |
|---|---|---|---|
| H1 | The 155 changed target rows directly expose the changed L3 tokens often enough to move L1. | `REFUTED` as sole cause | Those 155 items account for only `873/131,837 = 0.66%` of Stage3 target events; 1,240/11,604 = 10.7% L1 loss is 16x larger in relative terms. |
| H2 | The target perturbation is amplified by the shared Stage2 encoder/L3 codebook/assignment: the final SID changes far more than 155 rows. | `SUPPORTED` | `5,586` L3 changes, `17.51%` of target events, `6,382` token-count change. The exact optimizer path is not separately identifiable under one seed. |
| H3 | Stage3's shared T5 token embedding/output softmax couples changed suffix tokens to first-token logits. | `SUPPORTED` (mechanism; aggregate) | `vocab_size=780`, one shared SID vocabulary; `17.51%` of target sequences carry a changed suffix. `COUNT_ONLY` gives no query-level attribution: `ATTRIBUTION_UNDERPOWERED`. |
| H4 | The autoregressive decoder changes L1 at inference because it sees a changed later token. | `REFUTED` as an inference-order claim | L1 is decoded first; a later L3 token cannot be an inference input to L1. The only decoder channel is training-time gradient coupling through shared weights, which is H3. |
| H5 | The moved target rows have geometry that pushes L3 codes across unstable boundaries. | `INCONCLUSIVE` | `154/155` direct moves change L3; one does not. Target is near-isotropic (`effective rank 31.83/31.83`, top-8 `0.259/0.262`) and tail norm is only `0.0557`; geometry alone does not explain a 5,586-row SID change. |
| H0 | The 5,586 L3 changes are optimization/run-to-run noise unrelated to the target change. | `INCONCLUSIVE` | Only one seed and no counterfactual control; cannot be separated under the frozen single-run rule. v63 is designed so the measured token-distribution channel is zero regardless of H0. |

## What this means for v63

The Stage3-visible leak is not "155 rows moved". It is **a 17.51% suffix-token
perturbation concentrated in low-exposure items**, accompanied by a global L3
token-count shift and per-prefix multiset changes. The v63 hypothesis therefore
does not try to tune the target amplitude. It removes the measured channel by
construction: the exported complete suffix multiset inside every frozen
`(L1,L2)` cell is exactly Phase-1's. If L1 still drops under that constraint,
the residual must be item-sequence association / shared-parameter coupling, not
token marginal distribution.

## Pre-training six questions (for the future v63 run; no run is authorized here)

1. **Problem:** v62's 155 target edits coincide with 5,586 L3 SID changes and a
   1,240 L1 drop; the token-distribution channel is the measured candidate.
2. **Evidence:** `LEAK_EVIDENCE.json`; H1 refuted as sole, H2/H3 supported,
   H0/H5 inconclusive.
3. **How v63 acts:** cell-locked curvature transport preserves the per-prefix
   complete suffix multiset, making the measured L3 histogram and cell-multiset
   deltas zero.
4. **Difference from v62:** v62 moved tail target rows and let the learned
   assignment rebalance globally; v63 freezes the cell suffix multiset and only
   permutes item-to-suffix transport within each cell.
5. **Metric:** Phase-1 single-card gates `L1 >= 11,604`, `full > 2,136`;
   `L1 < 11,604` is `V63_PREFIX_LEAK` regardless of L2/L3.
6. **If it fails:** if L1 still drops with zero token-distribution delta, the
   leak is item-association/decoder coupling; the cell-lock hypothesis is
   falsified and no amount of target-magnitude tuning can rescue it.

## Attribution boundary

`COUNT_ONLY=1` has no per-query predictions. No per-query or per-token causal
claim is made. Any future v63 per-query attribution must be pre-authorized
before its launch; otherwise the result is `ATTRIBUTION_UNDERPOWERED`.
