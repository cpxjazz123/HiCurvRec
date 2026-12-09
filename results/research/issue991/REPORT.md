# Issue #991 Phase 1 baseline calibration

Single card, latest deterministic framework, five frozen Euclidean motif
baselines, one full Stage2 -> SID -> Stage3 chain each. No Stage4, no R2
(issue update 2026-12-10), no replay, no multi-seed.

## Results

| motif | hits | R@10 | R@5 | NDCG@10 | NDCG@5 | SID sha256 | gate |
|---|---|---|---|---|---|---|---|
| wedge | 1981 | 0.0799693 | 0.0672534 | 0.0624874 | 0.0583924 | 37fd1903… | passed |
| m4 | 2021 | 0.0815840 | 0.0676167 | 0.0630037 | 0.0585048 | 4e02f547… | passed |
| m3 | 1778 | 0.0717746 | 0.0599063 | 0.0553812 | 0.0515632 | 019f29ed… | passed |
| recip_k64 | 2136 | 0.0862264 | 0.0721783 | 0.0668476 | 0.0623351 | 221404d6… | passed |
| ffl | 1769 | 0.0714113 | 0.0590586 | 0.0548134 | 0.0508413 | 81409248… | passed |

`n_eval = 24,772`; `hits = round(R@10 * n_eval)`.
`baseline_ref_single = hits`; `S_single = hits + 30`:
wedge 2011, m4 2051, m3 1808, recip_k64 2166, ffl 1799.

Full machine-readable summary: `BASELINE_BATCH_PHASE1.json`; per-run raw:
`PHASE1_RAW.json`; determinism gates are `passed` for all five (Stage2 2x10,
Stage3 2x2).

## Guards (SID)

| motif | L1 coll | L2 coll | L3 coll | L1 unique | L1_norm |
|---|---|---|---|---|---|
| wedge | 0.9749 | 0.3256 | 0.0357 | 249 | 0.9536 |
| m4 | 0.9752 | 0.3582 | 0.0397 | 246 | 0.9507 |
| m3 | 0.9762 | 0.4367 | 0.0740 | 236 | 0.9375 |
| recip_k64 | 0.9773 | 0.3973 | 0.0705 | 225 | 0.9466 |
| ffl | 0.9768 | 0.4365 | 0.0733 | 230 | 0.9422 |

`graphcoord_summary.json` collision/occupancy is recorded per motif in the JSON;
it agrees with the SID-derived L3 collision within the raw/extended-count
difference. `l1_hard_er` needs the removed `sid_layer_analysis` script and is
recorded as null, not fabricated. P/N/C is not applicable because the issue
fixes K≡1.

## Adapter differences

- `graphwedge_singlecard_calib_rq`: new copy of
  `graphcoord/TIGER_2018_graphwedge_rq`; only `train_rqvae.py` differs
  (ARM name + global-4096 accumulation). `model/*.py` byte-identical.
- m4/m3/ffl: existing `*_singlecard_calib_rq` #940 copies; `model/*.py`
  byte-identical to their `graphcoord` sources; only `train_rqvae.py` differs.
- recip_k64: `TIGER_2018_graphrecip_k64_base_rq` already has the accumulation
  plumbing; not modified. See `ADAPTER_DIFF.json`.

## Historical disclosure

Old results (wedge v28, m4 v32, m3 v34, recip v36, ffl v37/v38/v40) used mixed
protocols/lineages. They are **not** this issue's baseline and are not used in
the table above.

## Boundaries

No mechanism/hyperparameter/protocol/evaluation-set change; `model/*.py` zero
diff; no Stage4/R2; no replay; no multi-seed or repeat run.
