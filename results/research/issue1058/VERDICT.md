# Issue #1058 verdict — v24 edge-weight mechanism implementation

## Acceptance

| requirement | actual | evidence | verdict |
|---|---|---|---|
| five active trees discovered | 5/5 | `TREE_MANIFEST.json` `active_resolver_visible` | PASS |
| model byte identity | 20/20 | `TREE_MANIFEST.json` | PASS |
| frozen target SHA unchanged | all five recorded and unchanged | `TREE_MANIFEST.json` | PASS |
| zero-curvature bitwise Phase1 | 5/5 tests passed | `tests/test_v24_zero_target_*.py` | PASS |
| weights positive/bounded/symmetric/zero diagonal | 20/20 core tests passed | `tests/test_v24_edgeweight_*.py` | PASS |
| gradcheck non-zero | passed in each core test | `test_kernel_gradient_is_nonzero` | PASS |
| DDP gloo world=4 | OK on all five | `results/research/issue1058/smoke/*_ddp.log` | PASS |
| single-card CUDA | OK on all five | `results/research/issue1058/smoke/*_cuda.log` | PASS |
| no formal Stage2/SID/Stage3/Stage4 | no training launched | this report | PASS |
| gate fixture rejection | gate not used; no fixture path | `CONTRACT.md` | PASS (N/A) |

## Mechanism status

The implementation is complete and non-degenerate: all five ON builds have
`kernel_active=true`, `kernel_weight_all_one=false`, a positive bounded gain,
and a different target digest. Efficacy (H4) is intentionally **UNTESTED**; this
issue forbids formal training. The next issue may authorize always-ON runs and
L1/L2/L3 analysis.

## Infra boundary

No public runtime, asset, model, or frozen target was modified. The only new
files are the five candidate trees, their tests/scripts, and issue evidence.
