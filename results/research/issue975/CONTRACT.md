# Issue #975 CONTRACT — TIGER base_rq 确定性修复与 3 次复现验证

- issue: #975,body sha256 `da373e818c5bd3d6a2495a6a6ccd99b09037d3d38e7f10a5d804acdf47c7ef59`
- 基线 Git SHA:`9b5ae12ce822563683ae705277e5b473db35927f`
- INFRA_MODE: **BUILD**(Issue 明确"基础设施修复");不改模型/损失/超参/评估协议。
- 复制树:`stage2_RQ-VAE/TIGER_2018_base_rq_deterministic_calib_rq`;不覆盖 `TIGER_2018_base_rq` 与 #973 校准树。

## 验收清单

| # | 判据 | 阈值 | 状态 |
|---|---|---|---|
| C1 | `DETERMINISM_AUDIT.md` | 每项 fixed/inherent/accepted | 完成 |
| C2 | Phase A:2×10 epoch 同 seed | loss/码本/SID 逐位一致 | **PASS**(SID `8bdbffcc…`,ckpt `01b994c7…`,loss `59695675…`) |
| C3 | Phase B:3×1000 epoch | 三次 SID 逐位、hits 逐位;否则 span ≤10 + 残余清单 | **SID 逐位 `29ba4396…`**;hits 见 `PHASE_B_STAGE3.json` |
| C4 | 可复用确定性框架 | 入口/配置、`model/*.py` 零 diff | 完成(见 `ADAPTER_DIFF.diff`) |
| C5 | Stage4 PASS + R2 ×3 | — | 进行中 |
| C6 | 运行时代价 | vs FAST=True | 记录于 `REPORT.md` |

## 修改范围

- Stage2 校准树:环境设置(cuBLAS/OpenMP/PYTHONHASHSEED)、严格 deterministic、DataLoader generator、
  KMeans 固定种子/单线程(运行时 `threadpoolctl`)。`model/*.py` 零 diff。
- Stage3:`train_HG-Rec.py` 新增确定性模式(per-arm `DETERMINISTIC` 标记或 `GENREC_DETERMINISTIC=1`):
  `FAST=False`、`compile=False`、严格 deterministic、TF32 关闭;默认行为不变。受保护面测试
  `35 passed`。
