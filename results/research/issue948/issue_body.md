## 审计发现：#947 的 v33 通过替换 `graphcoord.py` 强行对齐 v23，破坏零曲率等价

`#947` 报告：

- 用当前复制源（冻结 `graphcoord/TIGER_2018_graphm3_rq`）构建时，m3 退化子空间使目标 vs v23 的 Procrustes 达 **0.353003**；
- 实现者改为**从 v23 `#840` 快照复制 `graphcoord.py`（带 `DEGENERATE_RTOL=0.01`）**，目标 Procrustes 降到 `2.9e-14`；
- 核形状与 v23 一致，零曲率声明为与 `graphm3.build_arrays` 逐位相等。

这有两个问题：

1. **零曲率等价被破坏**：`graphcoord.py` 换成 v23 版本后，候选的目标构造已经不是冻结基线 `graphcoord/TIGER_2018_graphm3_rq` 的 `build_arrays`；`K≡1` 时不可能同时等于“v23 目标”和“冻结基线目标”（两者 Procrustes 0.353）。因此“零曲率逐位相等”只对候选自己的 `build_arrays` 成立，不是对冻结基线。
2. **路径规范违规**：从已关闭候选 v23 `#840` 复制 `graphcoord.py`，违反“严禁从任何已关闭候选复制”的硬规则。

**结论**：v33 不能按现状授权实跑；其目标与判定线 `S_single(graphm3)=1,902`（冻结基线）不可比。

## 修复要求（仍严禁 Stage2/3）

1. **恢复冻结 `graphcoord.py`**：从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` 逐字节恢复；不得保留 v23 版本。
2. **只保留 v23 的核形状改动**：
   - 白盒诊断已指出，m3 上 v23 与 v32 shell 的唯一形状差异是 **alpha-gated centering**：v23 `z_bal = z − alpha·q50(z)`，m3 `alpha=0` → 不居中；v32 shell 无条件 `z − q50(z)`；
   - 在 v33 中实现 alpha-gated centering（m3 alpha=0 时**不居中**），其余核结构与 v28/v32 一致；
   - 不得再替换 `graphcoord.py`、不得从 v23 复制任何文件。
3. **零曲率严格等价**：`g=0`/零曲率 → `K≡1` 且与冻结 `graphm3.build_arrays` **逐位相等**（含 `content_digest`）。
4. **目标差异如实记录**：v33 目标 vs v23 的 Procrustes 预计仍约 0.353（来自冻结 graphcoord 的退化子空间旋转），这是**允许的 lineage 差异**；不得为消除它而改 `graphcoord`。
5. **单测**：
   - 零曲率逐位等价（对冻结 `build_arrays`）；
   - alpha-gated centering 行为：alpha=0 不居中、alpha>0 居中；与 v23 的核值在 alpha=0 时逐位一致；
   - 正定有界、去自环、`gradcheck`、零权重、同度拓扑；
   - 5+ 变异、CPU gloo DDP `world=4` + 单卡 CUDA smoke；容量守卫。
6. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

修复实现 + 单测/smoke + 冻结 `build_arrays` 零曲率逐位等价报告齐全；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑 graphm3 v33（判定线 `S_single=1,902`）。

## 备注

- 判定线不变：`S_single(graphm3)=1,902`；四卡 v23 2,414 只披露。
- 这是实施修复，不是新机制；不得借机调 p/caps 等参数。
