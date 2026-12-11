# Issue #1060 run log

- issue: 1060
- title: 【图结构监督迭代】【机制实施】v25 L1 保持的两尺度曲率边权（pilot-first，禁训）
- body sha256: `bfdd5396d641988c7d6fbe7f229bd860e126d83ccad43515b7580899449d7a46`
- INFRA_MODE: `FROZEN` (implementation-only; no infrastructure work authorized)
- training required: **no** (issue explicitly forbids Stage2/SID/Stage3/Stage4)

## Commands and results

| command | result |
|---|---|
| candidate `pytest tests -q` | 82 passed, 1 NumPy deprecation warning |
| gloo `torchrun --nproc_per_node=4 scripts/ddp_smoke.py` | `DDP_OK world=4` |
| `scripts/cuda_smoke.py` | `CUDA_OK` |
| model comparison | 4/4 byte-identical |
| `stage2_trees()` discovery | v25 tree visible |
| ON build on the frozen graph | `local_edges>0`, `long_range_edges>0`, `kernel_local_all_one=true`, target digest changed |

## Not run

No Stage2, SID export/admission, Stage3, Stage4, R2, replay, or other motif.
