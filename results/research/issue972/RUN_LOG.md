# Issue #972 RUN LOG

- issue: #972;body sha256 `da19faea4879d06945a7f3cd2bd23efafe2bd140ed510070eece37a90c5898c1`
- 基线 Git SHA:`4926ac1fc5450c4781157506c1295b9d01fcc860`
- INFRA_MODE: FROZEN;无训练,仅有 CPU gloo 与单卡 CUDA 前向/反向 smoke。

| 步骤 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 基线登记 | sha256 冻结树 + 输入 | `BASELINE_SHA256SUMS.txt` | 完成 |
| 复制 | 冻结树 → v40 | `COPY_MANIFEST.json` | 16 源 + 7 新增,model 零 diff |
| 目标构建 | `scripts/build_target_v40.py` | `BUILD_TARGET.log` | sha `e7e75f94645c…`,valid 7,432 |
| 诊断 | `diagnose.py` | `DIAGNOSE.log`,`DIAGNOSIS.json` | rank `31.226869` > 10 |
| 全量测试 | `pytest <v40>/tests` | `PYTEST_FULL.log` | 52 passed |
| 变异红证 | `pytest tests/test_v40_mutations.py` | `RED_PROOF.log` | 6 passed |
| DDP smoke | `scripts/ddp_smoke.py` | `DDP_SMOKE.log` | `DDP_OK world=4` |
| CUDA smoke | `scripts/cuda_smoke.py` | `CUDA_SMOKE.log` | `CUDA_OK`(A100) |
| 容量守卫 | `pytest tests/test_l1_guard_capacity.py` | `GUARD.log` | 3 passed |

## 备注

- 一个初始变异"移除零增益分支"不可检出:极小非零 gain 在 float64 下 exp 舍入为 1,目标与冻结逐位相同;
  该变异已删除,保留 6 个可检出变异(≥5)。
