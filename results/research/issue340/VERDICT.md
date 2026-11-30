# Issue #340 — VERDICT

## Identity (C1/C2)

| arm | Stage2 run | collision | SID sha256 | Stage3 | R@10 |
|---|---|---|---|---|---|
| hardT (candidate) | stage2_ad6cf8fc08f44262aca9d3812e49d471 | 0.052913 | b8938dbc… | Nov-30-2026_14-03-16 | 0.094620 |
| hardC (control) | stage2_4ef9375e1c054275bf1c083e09039b45 | 0.050191 | 3325e5e2… | Nov-30-2026_14-17-55 | 0.095067 |

The mechanism: the same positives/negatives (byte-identical between the arms); the hard slots
(same-L1/diff-L2, K_HARD=2) assigned to 1,191 closed-triangle anchors (the candidate) vs the same
1,191 legal non-triangle anchors (the control); the other anchors' hard slots from the regular
pool; the hard slots differ in 13,943 positions; the trees inherit the #334 per-row branch fix.
Both Stage3 runs are the 4-rank DDP layout (global batch 16,384; the earlier 2018 Stage3 cohort was
single-GPU, global 4,096 — a layout difference recorded as a limit).

## The primary (C3): FAIL

The overall paired Recall@10: the candidate 0.094620 vs the control 0.095067; **Δ −0.000444
[−0.00250, +0.00170]**; the net −11 hits. The pre-registered criterion (the 95 % CI lower > 0)
**fails** — the closed-triangle-targeted hard negatives do not improve the recall over the matched
control.

## The mechanism metric (C3)

The closed-triangle test subgroup (2,856 rows; 60.4 % both-L1 = 1,725 rows): the correct L2 survival
**0.8087 (candidate) vs 0.8093 (control); Δ −0.0006 [−0.0139, +0.0128]** — **no improvement**.
The whole triangle subgroup: the L1 0.6936/0.6964; the L2 0.5067/0.5158; the full SID 0.4895/0.4997;
the net **−29 hits** (the control marginally better). The disjoint topology reconciliation (the
#339 signatures × the SID-sharing classes): the cell nets sum to the overall −11 (the identity).

## Conclusion (C4)

* The closed-triangle-targeted hard negatives **do not improve** the overall recall (−0.000444,
  n.s.) nor the mechanism metric (the closed-triangle both-L1 L2 survival −0.0006, n.s.).
* The same budget on the legal non-triangle positives (the control) is marginally better on the
  triangle subgroup (−29 net hits for the candidate). The hard-negative budget allocation to the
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
