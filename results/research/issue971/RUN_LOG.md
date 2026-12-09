# Issue #971 RUN LOG

- issue: #971;body sha256 `89d208414e3551a9b0b2f85b3174375a269e0702b15bbb061e416e1006a1579e`
- 基线 Git SHA:`6219580820937697ca3fd7565cf4492fa587cd50`
- INFRA_MODE: FROZEN;无训练,仅有 CPU gloo 与单卡 CUDA 前向/反向 smoke。

| 步骤 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 基线登记 | sha256 冻结树 + 输入 | `BASELINE_SHA256SUMS.txt` | 完成 |
| 复制 | 冻结树 → v39 | `COPY_MANIFEST.json` | 16 源 + 7 新增,model 零 diff |
| 目标构建 | `scripts/build_target_v39.py` | `BUILD_TARGET.log` | sha `dd3ffd037728…`,valid 6,883 |
| 诊断 | `diagnose.py` | `DIAGNOSE.log`,`DIAGNOSIS.json` | rank `4.232544` < 4.2402533 |
| 全量测试 | `pytest <v39>/tests` | `PYTEST_FULL.log` | 54 passed |
| 变异红证 | `pytest tests/test_v39_mutations.py` | `RED_PROOF.log` | 7 passed |
| DDP smoke | `scripts/ddp_smoke.py` | `DDP_SMOKE.log` | `DDP_OK world=4` |
| CUDA smoke | `scripts/cuda_smoke.py` | `CUDA_SMOKE.log` | `CUDA_OK`(A100) |
| 容量守卫 | `pytest tests/test_l1_guard_capacity.py` | `GUARD.log` | 3 passed |

## 修正记录

- 构建时发现用 `1/β` 反推未阻尼核会触发 β 范围校验;改为 `directed_kernel_adjacency` 直接返回
  未阻尼几何权重,身份不再做反推(构建前修复,不影响最终证据)。
