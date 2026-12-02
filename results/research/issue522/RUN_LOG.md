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
