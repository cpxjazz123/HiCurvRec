# Issue #1059 report — v24 recip pilot formal run

## Result

**NEGATIVE**: v24 recip pilot reaches **1,953** Stage3 hits@10 vs the Phase 1
recip baseline **2,136** (`R@10 0.078839` vs `0.086226`). Per the issue's
first-negative stop rule, no later motif, Stage4, R2, replay, second seed, or
second formal run was executed.

## Stage2

- run_id: `stage2_4ef672ac6a7243b6871ef8b295517376`
- tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v24_edgeweight_active_rq`
- single card; micro-batch 1024; gradient accumulation 4; global 4096
- 1000 epochs; seed 42; KMeans `random_state=42`
- final collision: `0.03799637169925418`
- SID sha256: `69920877bb9a43ef96248d250964feff04145991082242ad0c9cd47b08518b8b`
- checkpoint sha256: `038e4faf8a2a94df8b762c13fc1e8e3ca8bae1e6feef76281575678847cf3ee2`
- occupancy (unique/max bucket): L1 254/242, L2 256/186, L3 256/80
- curvature P/N/C: 851 / 754 / 8317
- edge weight: gain 0.2345894517, kernel [0.8895815, 1.2643896],
  mean 1.0077337, enhanced 0.1598506, damped 0.1060903,
  fingerprint `406585373ee66b3155582e40`
- `l1_hard_er`: null (unavailable from SID; Phase 1 also null)

The worker completion receipt failed after training because `_stage2_finished`
was missing from the wildcard import; the bug was fixed, the checkpoint was
rebound through the existing launcher helper, and the export manifest was
rebuilt from the checkpoint. No retraining was performed. Evidence:
`STAGE2_EVIDENCE.json`.

## Stage3

- single card; per-rank 1024; infer batch 512; 150 epochs; seed 42; beam 20
- `fast=False`, `compile=False`, deterministic=True
- test_final: `n_eval=24772`, R@10 `0.07883901178750202`,
  R@5 `0.06567899241078637`, NDCG@10 `0.060391198346009596`
- layer hits from the same-run `decode_trace.npz`: L1 9,957; L2 3,229;
  L3 2,515; full 1,953
- trace manifest/merge: `rank_mismatches=0`, 24,772 rows
- evidence: `STAGE3_EVIDENCE.json`, `status_finished.json`

## Infrastructure deviations disclosed

The post-refactor tree had four blocking defects: worker `sys.path`, warm-daemon
path, missing `_stage2_finished`/`anticollapse`, and `export_check` root. They
were repaired only to launch the already-authorized locked candidate; model and
frozen targets were untouched. This is recorded in `VERDICT.md` rather than
hidden.

## Decision

Negative branch executed: layer diagnosis is in `LAYER_DIAGNOSIS.md`. No further
run is authorized by this issue; the next mechanism requires a separate
first-stage implementation issue.
