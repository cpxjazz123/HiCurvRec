# Issue #975 REPORT — TIGER base_rq 确定性修复与 3 次复现验证

## 1. 修复内容(INFRA_MODE=BUILD,`model/*.py` 零 diff)

- Stage2 校准树 `TIGER_2018_base_rq_deterministic_calib_rq`:严格 deterministic、TF32 关闭、
  cuBLAS workspace(`import torch` 前)、DataLoader 显式 generator/worker seed、KMeans 固定种子与运行时单线程。
- Stage3 `train_HG-Rec.py`:新增确定性模式(per-arm `DETERMINISTIC` 标记或 `GENREC_DETERMINISTIC=1`),
  `FAST=False`、`compile=False`、严格 deterministic;默认行为不变。受保护面测试 **35 passed**。

## 2. Phase A(2×10 epoch)

| 项 | run1 | run2 | 逐位 |
|---|---|---|---|
| SID sha256 | `8bdbffcc…` | `8bdbffcc…` | **是** |
| checkpoint sha256 | `01b994c7…` | `01b994c7…` | **是** |
| epoch-loss 序列 | `59695675…` | `59695675…` | **是** |

## 3. Phase B — Stage2(3×1000 epoch)

| 阶段 | SID 集合 | SID 逐位 |
|---|---|---|
| 修复前(v1) | `9555ae8f / 4eb7e01a / b56bac81` | 否 |
| **修复后(v2)** | **`29ba4396` ×3** | **是** |

- 修复后 checkpoint 仍不同(`809c35e3 / 9e203395 / 1d95c327`):1000 epoch 内权重末位残留差异;
  码字分配对这些末位差异不敏感,SID 逐位一致。该残留记入 `DIVERGENCE.md` §3 的 accepted/inherent 清单。

## 4. Phase B — Stage3(3×150 epoch,确定性模式)

| run | generation | hits | R@10 | R@5 | NDCG@10 | checkpoint sha | Stage4 | R2 |
|---|---|---:|---|---|---|---|---|---|
| Dec-09-2026_20-01-45 | `Dec-09-2026_20-01-45` | 1744 | `0.07040207` | `0.05804941` | `0.05418853` | `b5e6d415` | PASS | `492` |
| Dec-09-2026_20-53-20 | `Dec-09-2026_20-53-20` | 1744 | `0.07040207` | `0.05804941` | `0.05418853` | `b5e6d415` | PASS | `493` |
| Dec-09-2026_21-45-12 | `Dec-09-2026_21-45-12` | 1744 | `0.07040207` | `0.05804941` | `0.05418853` | `b5e6d415` | PASS | `494` |

- **三次 SID / hits / R@10 / checkpoint 逐位一致,span = 0**(目标 ≤10);
- 对照 #973:三次 SID 不同、span **367**;本 Issue 把 SID 差异消除到 0、hits span 到 0。

## 5. 运行时代价

| 模式 | Stage3 单次 150 epoch |
|---|---|
| `FAST=True + compile`(#957/#964 实测) | ~28–31 min |
| **确定性(FAST/compile off)** | **~52 min**(`20:01→20:53`,`20:53→21:45`) |

约 **1.8×** 时间;Stage2 KMeans 单线程代价数十秒,相对 1000 epoch 可忽略。

## 6. 残余非确定性

- Stage2 checkpoint 字节在三次 1000-epoch 运行间仍不同(权重末位),但 SID 逐位一致、Stage3 三代的
  hits/checkpoint 逐位一致;
- 逐项来源与排除证据见 `DETERMINISM_AUDIT.md` 与 `DIVERGENCE.md`。

## 7. 验收

| # | 判据 | 结果 |
|---|---|---|
| C1 | 审计文档 | `DETERMINISM_AUDIT.md` |
| C2 | Phase A 逐位 | **PASS** |
| C3 | Phase B SID/指标逐位(或 span ≤10) | **PASS,span 0** |
| C4 | 可复用框架 + model 零 diff | `ADAPTER_DIFF.diff`,单测 35 passed |
| C5 | Stage4 PASS + R2 ×3 | PASS,`492/493/494` |
| C6 | 运行时代价 | ~1.8×(已记录) |
