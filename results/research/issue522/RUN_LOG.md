# Issue #522 run log

## Mode
`FROZEN`: candidate mechanism + dedicated tests only. Candidate tree
`stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv_rq` is a file-for-file copy of
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` with the #517 Gyro primitives reused.

- Arm: `TIGER_2018_graphm3_hiercurv_rq`
- Ricci target: `results/research/issue522/motif_tri_ricci.npz`
  sha256 `d82b20e0b34f1068b3944c37194d9a87f9d108664620dfc8cf1549a52673750e`,
  content digest `a25223328cbcd30ed2e10dfe7cf8ced86e56c21033d676933fd5fa3be9bdfa73`,
  valid 7,852 / masked 2,070, positive share 0.5, range [-0.2410, 0.25].

## Engineering fault at 2026-12-03T04:41 (run stage2_de7d7196a8344156bc514ce7d1bd8b60)
The per-eval curvature trace ran a rank-0-only `raw_module(sample)` forward after the
`_skip_ddp_reduce` flag had been cleared, so the VQ layer entered an `all_reduce` while
ranks 1-3 waited at `dist.barrier`: deadlock after epoch 549, no SID exported. Fix:
`_rank0_rq_inference` context manager guards every rank-0 RQ forward (eval trace and
export audit); regression test `tests/test_rank0_inference.py`. The stopped dispatch is
not a formal run and is superseded below.

## Stage2 formal run (2026-12-03T04:43–04:45)
- dispatch/run `stage2_2ed6537c297f442b83a801e9d63c4061`, four ranks, 1000 epochs, 81.3 s.
- completion receipt `status=completed`, exit 0, source digest `97125cfd...7152e9`.
- SID: `item_sids.json` sha256 `af9e84c2...3755666`; occupancy 238/256/256;
  collision 0.075388 (trainer) / 0.075186 (extended SID); unique after extend 9,922.
- audit: `graphcoord_head.json` audit_loss `0.0444347`, swap delta `6.37e-5`.
- curvature at endpoint: prefix mean `0.02647`, std `0.07198`, q10/q90 quoted in metrics,
  positive share `0.6600`, `c3 = [0.0280, 0.0262, 0.0397, 0.0351]`,
  Ricci Pearson `0.3741`, Spearman `0.3392`.
- layered record `results/stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv_rq/stage2_metrics/af9e84c2....json`
  (script `measure_stage2.py`, log `measure_stage2.log`), produced before reading any Stage3 score.
