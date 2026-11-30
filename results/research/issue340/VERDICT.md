# Issue #340 — VERDICT

## Identity (C1/C2)

| arm | Stage2 run | collision | SID sha256 | Stage3 | R@10 |
|---|---|---|---|---|---|
| hardT (candidate) | stage2_ad6cf8fc08f44262aca9d3812e49d471 | 0.052913 | b8938dbc… | Nov-30-2026_15-14-00 (fixed-beam re-eval) | 0.095632 |
| hardC (control) | stage2_4ef9375e1c054275bf1c083e09039b45 | 0.050191 | 3325e5e2… | Nov-30-2026_15-15-39 (fixed-beam re-eval) | 0.095874 |

The mechanism: the same positives/negatives (byte-identical between the arms); the hard slots
(same-L1/diff-L2, K_HARD=2) assigned to 1,191 closed-triangle anchors (the candidate) vs the same
1,191 legal non-triangle anchors (the control); the other anchors' hard slots from the regular
pool; the hard slots differ in 13,943 positions; the trees inherit the #334 per-row branch fix.
Both Stage3 runs are the 4-rank DDP layout (global batch 16,384; the earlier 2018 Stage3 cohort was
single-GPU, global 4,096 — a layout difference recorded as a limit).

## The primary (C3): FAIL

The overall paired Recall@10 (the fixed-beam, reproducible evaluations; the original DDP evals
gave 0.094620/0.095067 — the difference is the beam tie-breaks): the candidate 0.095632 vs the
control 0.095874; **Δ −0.000242 [−0.002422, +0.001938]**; the net −6 hits. The pre-registered criterion (the 95 % CI lower > 0)
**fails** — the closed-triangle-targeted hard negatives do not improve the recall over the matched
control.

## The mechanism metric (C3)

The closed-triangle test subgroup (2,856 rows; 60.4 % both-L1 = 1,726 rows): the correct L2 survival
**0.8111 (candidate) vs 0.8088 (control); Δ +0.0023 [−0.0110, +0.0156]** — the CI crosses zero, **no
significant improvement**. The whole triangle subgroup: the L1 0.6915/0.6985; the L2 0.5102/0.5179;
the full SID 0.4919/0.5035; the net **−33 hits** (the control marginally better). The disjoint topology reconciliation (the
#339 signatures × the SID-sharing classes): the cell nets sum to the overall −6 (the identity).

## Conclusion (C4)

* The closed-triangle-targeted hard negatives **do not improve** the overall recall (−0.000242,
  n.s.) nor the mechanism metric (the closed-triangle both-L1 L2 survival +0.0023, CI crossing
  zero).
* The same budget on the legal non-triangle positives (the control) is marginally better on the
  triangle subgroup (−33 net hits for the candidate). The hard-negative budget allocation to the
  triangle structure is **not an effective lever** for the L2 survival or recall under this
  protocol.
* The archived-group comparison (the candidate vs the historical dcb/base) is not a single-factor
  control; the result is the matched-control verdict.

## Limits

The DDP Stage3 layout differs from the earlier single-GPU cohort; the decode_trace artifact is
absent for the DDP runs (the existing producer assumes the single-file rank0 dump and refuses the
four shards); the per-sample survival was computed from the prediction shards (the topk SIDs = the
final candidate survival; the trace's per-step history is not available → the stepwise first-drop
is NOT_AVAILABLE). The test-only single-GPU eval was attempted and abandoned (the trainer's SID
path resolution; the DDP test_final is complete and valid).

Artifacts: `TABLES_340.json`, `EVAL_340.json`, `analysis_340.py`, `build_340.py`, `RUN_LOG.md`.

## Follow-up: the deterministic beam and the trace (owner request, 2026-11-30)

The DDP Stage3 runs' predictions could not be reproduced by the read-only replay (976/24,772 rank
mismatches from the beam tie-breaks). Fixes landed:

* the decode-trace producer merges every `predictions/rank*.jsonl` shard and checks the replay rows
  against the archived rows before the rank comparison (the regression tests in
  `results/research/issue139/test_decode_trace_shards.py`);
* the beam selections (`stage3_T5Train/sid_beam_search.py` and the replay's `traced_search`) use the
  **stable sort** instead of `torch.topk`, so equal scores keep the (parent beam, token) order; the
  regression tests in `results/research/issue139/test_beam_tiebreak.py`;
* the two arms were re-evaluated with the fixed beam via the trainer's test-only path (the
  checkpoints unchanged): the hardT 0.095632, the hardC 0.095874; the decode traces reproduce the
  re-evaluations exactly (**rank_mismatches 0**);
* the R2 archives: **r2:genrec/132/** (hardT), **r2:genrec/133/** (hardC) — the five pieces
  complete.
