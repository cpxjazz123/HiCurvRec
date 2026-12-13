# Issue #1150 report - v60c repair

**Status: PASS (offline evidence repair; no training).**

## Repair result

| item | value |
|---|---:|
| first-minibatch non-absorbable ratio | **0.935578** |
| 1,024-valid-item non-absorbable ratio | **0.903233** |
| gate (`>=0.10`) | **PASS** |
| `P0 Delta` max | **9.18e-19** |
| L1 SID mismatches | **0 / 9,922** |
| model files | 4/4 identical to euclidean_5motif |
| tests | **12 passed** |

The prior `INERT_READOUT` was caused by using `1 - residual` (absorbability)
against a `>=0.10` threshold. The correct quantity is the non-absorbable ratio,
which is above 0.90. The first-minibatch and 1,024-item estimates are both in
`OFFLINE_CHECK.json`; the gate uses the first minibatch.

## Identity

- Graph SHA `775f99b7...`
- Phase-1 SID `221404d6...`
- Checkpoint `d4b70223...` (e470 Phase-1); distinct from the 5d6f/`47f0ab77...`
  prefix checkpoint. This is recorded in the JSON.
- No contradictory precheck JSON remains: the issue copy equals the tree copy
  (`433e5ad8...`).

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training, no Stage3 rerank, no tuning.
