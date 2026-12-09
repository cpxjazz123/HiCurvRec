# Issue #986 逐 ARM Phase A 矩阵

seed 42,2×10 epoch,独立进程,`run_det.py`。判定字段:`first_batch_sha`、`init_sha`、
`epoch_loss_sha`、`sid_sha`。

| ARM | first_batch | init | loss | SID | verdict |
|---|---|---|---|---|---|
| lamia | ✓ | ✓ | ✓ | ✓ | PASS |
| flexcode | ✓ | ✓ | ✓ | ✓ | PASS |
| prq | ✓ | ✓ | ✓ | ✓ | PASS |
| pat | ✓ | ✓ | ✓ | ✓ | PASS |
| card | ✓ | ✓ | ✓ | ✓ | PASS |
| simcit | ✓ | ✓ | ✓ | ✓ | PASS |
| grisrq | ✗ | ✗ | ✗ | ✗ | INHERENT/EXCEPTION |
| rot2 | ✓ | ✓ | ✓ | ✓ | PASS |
| qinco3 | ✓ | ✓ | ✓ | ✓ | PASS |
| hgrec3 | ✓ | ✓ | ✓ | ✓ | PASS |
| drqk | ✓ | ✓ | ✓ | ✓ | PASS |
| guided | ✓ | ✓ | ✓ | ✓ | PASS |
| r3 | ✓ | ✓ | ✓ | ✓ | PASS |
| cost3 | ✓ | ✓ | ✓ | ✓ | PASS |
| quasid2 | ✓ | ✓ | ✓ | ✓ | PASS |
| grit3 | ✓ | ✓ | ✓ | ✓ | PASS |

15/16 arms pass all four fields. GrIS is the only exception; see `DIVERGENCE.md`.
All arms are launched by the same command:

```bash
python tools/research/determinism/run_det.py --tree stage2_RQ-VAE/reproduce/<ARM> \
  --seed 42 --epochs 10 --out <dir>
```

`model/*.py` was not modified by this Issue. PRQ has no gradient epochs (post-hoc
KMeans); its 10-epoch Phase A is still two independent exports and passes.
