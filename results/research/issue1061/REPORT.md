# Issue #1061 report — v25 recip pilot

## Headline

| metric | Phase 1 | v24 | v25 | v25 - Phase 1 |
|---|---:|---:|---:|---:|
| full hits@10 | 2,136 | 1,953 | **2,028** | **-108** |
| R@10 | 0.0862264 | 0.0788390 | **0.0818666** | -0.0043598 |
| R@5 | 0.0721783 | 0.0656790 | 0.0668497 | -0.0053286 |
| NDCG@10 | 0.0668476 | 0.0603912 | 0.0626926 | -0.0041550 |
| L1 survived | 11,604 | 9,957 | **10,309** | **-1,295** |
| L2 survived | 3,732 | 3,229 | 3,325 | -407 |
| L3 survived | 2,788 | 2,515 | 2,543 | -245 |

**Verdict: NEGATIVE.** v25 improves over v24 (+75 full, +352 L1) but does not
beat the Phase 1 baseline and does not recover L1 to 11,604. The issue's
positive criterion is not met. Per the issue, the line stops here; no other
motif, Stage4, R2, replay, second seed, or repeated run was executed.

## Stage2

- run_id: `stage2_ce5f0e8acd48439a8118fffe7749fea4`
- single card `world_size=1`; micro-batch 1024; gradient accumulation 4;
  global batch 4096; 1000 epochs; seed 42
- SID sha256 `3b106fc7...`; checkpoint `8c6aa04b...`
- collision 0.036585; occupancy L1 252/263, L2 256/203, L3 256/106
- curvature P/N/C 851 / 754 / 8317; local edges 138,154 (59.9%), long-range
  92,574 (40.1%); kernel [0.89057, 1.26439]
- The completion receipt reports `world_size=4`; the native log, metrics and
  `graphcoord_summary.json` report `world_size=1`. The latter are authoritative;
  the receipt field is a runtime reporting defect.

## Stage3

- single card; per-rank 1024; infer batch 512; 150 epochs; seed 42; beam 20;
  same-run beam; `decode_trace.npz` merged with `rank_mismatches=0`
- `test_final.json`: n_eval 24,772; R@10 0.0818666; checkpoint
  `c3cba2e8...`
- layer hits: L1 10,309; L2 3,325; L3 2,543; full 2,028

## Evidence

`STAGE2_EVIDENCE.json`, `STAGE3_EVIDENCE.json`, `LAYER_DIAGNOSIS.md`,
`TARGET_NUMERICAL.json`, `SID_CHANGE.json`, `STAGE2`/`STAGE3` logs and traces.
