## 任务定位（两段式工作流 — 定时任务白盒审查未通过：机制实施修复，严禁启动 Stage2/3 训练）

在白盒审查上一轮第一段实施 Issue #846（`stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/`，SHA `7cddf81153` / `4a094d2ae6`）时，确认 `model/*.py` 零 diff、零曲率 `K≡1`、有向邻接无自环、以及 `graphffl`（`alpha=0`）下目标 `e2db5b28…` 与 `v20 #826` / `v9 #774` 逐位一致；但发现 **1 处公式级实现缺陷**，暂不授权 Stage2/3/4 实跑：

### 白盒审查发现的具体缺陷
- **位置**：`stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/geokernel_v23_ffl.py` 第 184–205 行（`signed_block_weights` 与 `score()`）
- **缺陷内容**：`score()` 中计算局部块权重仍沿用了 `v20` 模板的纯有符号权重 `w = signed_block_weights(c) = c / (|c|.sum() + 1e-30)`，**遗漏了 `v22/v23` 统一公式的流形混合局部块权重**：
  ```python
  w_signed = c / (np.abs(c).sum() + 1e-30)
  w_unsigned = np.abs(c) / (np.abs(c).sum() + 1e-30)
  w = (1.0 - alpha) * w_signed + alpha * w_unsigned
  ```
- **影响**：虽然在 `graphffl` 自身全正曲率（`alpha = 0.0`）下数值结果不变，但导致 `geokernel_v23_ffl.py` 与 `geokernel_v22_wedge.py` / `geokernel_v23_m3.py` / `geokernel_v23_recip.py` 的统一公式代码不一致；当传入混合曲率（`alpha > 0`）测试时，`geokernel_v23_ffl.py` 的 `score()` / `kernel_value()` 输出会偏离 `K_geo v23` 统一公式。

---

## 1. 修复要求（无训练）

1. 在 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/geokernel_v23_ffl.py` 的 `score()` 中补齐 `K_geo v23` 完整局部块权重混合公式：
   `w = (1.0 - alpha) * w_signed + alpha * w_unsigned`（与 `geokernel_v23_m3.py` / `geokernel_v23_recip.py` 逐行对齐），并同步更新 `identity` 记录字段（如 `local_weight_rule`）。
2. 验证修复后在 `graphffl`（`alpha = 0.0`）上目标文件 `results/research/issue846/graphffl_geokernel_v23_coords.npz`（或重生成目标）与 `e2db5b28…` / `v20 #826` 保持逐位一致，同时补充混合曲率（`alpha > 0`）下 `geokernel_v23_ffl.kernel_value()` 与 `geokernel_v23_m3.kernel_value()` 数值一致的回归单测（`abs_diff < 1e-12`）。
3. **硬性约束**：
   - 保持 `model/*.py` 4/4 与源树 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/model/*.py` 逐字节一致；
   - 严禁修改 `tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；
   - **严禁在本 Issue 内启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**。

---

## 2. 验收清单

1. 给出修复后 `geokernel_v23_ffl.py` 的精确 diff 与文件 SHA-256，核验 `model/*.py` 零 diff；
2. 全量 pytest 通过（含新增的 `alpha > 0` 混合曲率与 `v23_m3` / `v23_recip` 公式一致性回归单测）；
3. 真实 `world_size=4` DDP smoke（gloo 4 ranks, finite/nonzero grad）PASS；
4. 确认目标与 `target_identity.json` 自洽后关闭本 Issue，等待下一轮白盒复审通过后授权第二段实跑。

