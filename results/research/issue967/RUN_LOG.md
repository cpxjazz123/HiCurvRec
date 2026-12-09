# Issue #967 RUN LOG

- issue: #967;body sha256 `3871161f383d833bbdd646d95744751c16e98cb540b8efe8d22b263db0cde1dc`
- 基线 Git SHA:`877e90b9d78ce024dd4d307185661df088840976`
- INFRA_MODE: FROZEN;无训练,仅有 CPU gloo 与单卡 CUDA 前向/反向 smoke。

| 步骤 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 基线登记 | sha256 冻结树 + 输入 | `BASELINE_SHA256SUMS.txt` | 完成 |
| 复制 | 冻结树 → v38 | `COPY_MANIFEST.json` | 16 源 + 8 新增,model 零 diff |
| 目标构建 | `scripts/build_target_v38.py` | `BUILD_TARGET.log` | sha `f118c2265b56…`,valid 6,883 |
| 诊断 | `diagnose.py` | `DIAGNOSE.log`,`DIAGNOSIS.json` | v37 一致,v23 `6.34e-05` |
| 全量测试 | `pytest <v38>/tests` | `PYTEST_FULL.log` | 61 passed |
| 变异红证 | `pytest tests/test_v38_mutations.py` | `RED_PROOF.log` | 8 passed |
| DDP smoke | `scripts/ddp_smoke.py` | `DDP_SMOKE.log` | `DDP_OK world=4` |
| CUDA smoke | `scripts/cuda_smoke.py` | `CUDA_SMOKE.log` | `CUDA_OK`(A100) |
| 容量守卫 | `pytest tests/test_l1_guard_capacity.py` | `GUARD.log` | 3 passed |

## 备注

- trainer 的 L2 监督路径用 `g = identity["gain"]`;`g=0` 时整个分支被跳过且损失/梯度严格中性;
- 第二段若授权单卡 global 4096,需按 #964 先例只加梯度累积 plumbing,并记录 diff。
