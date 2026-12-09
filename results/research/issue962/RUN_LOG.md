# Issue #962 RUN LOG

- issue: #962;body sha256 `2cb834aed761c809e1259fd7423e32239bb8bc133f501a41ae5d1a57a0505ca4`
- 基线 Git SHA:`2e800e999e488c8b0b068b3ebcdf7c4cc9fed788`
- INFRA_MODE: FROZEN;无 GPU 训练,仅有 CPU gloo 与单卡 CUDA 前向/反向 smoke。
- 判定依据:Issue 明确"严禁 Stage2/SID 准入/Stage3/Stage4",因此本轮无训练。

## 步骤与日志

| 步骤 | 命令 | 日志 | 结果 |
|---|---|---|---|
| 基线登记 | sha256 冻结树 + 冻结输入 | `BASELINE_SHA256SUMS.txt`,`BASELINE_COMMIT.txt` | 25 行 |
| 复制 | 冻结树 → v37 | `COPY_MANIFEST.json` | 16 源 + 7 新增,model 零 diff |
| 目标构建 | `scripts/build_target_v37.py` | `BUILD_TARGET.log` | sha `f118c2265b56…`,valid 6,883 |
| 形状诊断 | `diagnose.py` | `DIAGNOSE.log`,`DIAGNOSIS.json`,`TARGET_COMPARE.json` | Procrustes `6.34e-5` |
| 全量测试 | `pytest <v37>/tests -q` | `PYTEST_FULL.log` | 55 passed |
| 变异红证 | `pytest tests/test_v37_mutations.py` | `RED_PROOF.log` | 6 passed |
| DDP smoke | `scripts/ddp_smoke.py` | `DDP_SMOKE.log` | `DDP_OK world=4` |
| CUDA smoke | `scripts/cuda_smoke.py` | `CUDA_SMOKE.log` | `CUDA_OK`(A100) |
| 容量守卫 | `pytest tests/test_l1_guard_capacity.py` | `GUARD.log` | 4 passed |

## 备注

- 构建目标时发现空 FFL 邻接(无模体图)会在核路径触发空分位数错误;已在
  `directed_kernel_adjacency` 加 `nnz==0` 早退并在同度拓扑测试中覆盖(修复属机制模块,已在最终
  测试前完成)。
