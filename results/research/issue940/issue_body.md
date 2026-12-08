## 背景：v32 核/目标与 v20 几乎相同，却仍低 388；单卡口径是最大嫌疑

`#938` graphm4 v32：

- 核统计与 v20 **逐位相同**（K `0.890155/0.993614/1.110925/0.997690`，范围 1.248012×）；
- 目标 Procrustes vs v20 **0.004349**；mu max 9.34e-5；
- 但 Stage3 = **1,984**，比 v20（2,372，**四卡 DDP**）低 388，比四卡 baseline 2,306 低 322。

v20 与其它历史基线都是**四卡 DDP、global 4096**；v32 是**单卡、micro-batch 1024 × accum 4、global 4096**。虽然 effective global 相同，但**梯度累积 4 次 vs 4 卡 DDP 求和的优化动力学不同**，加上单卡 v20 的 `graphcoord` 代际差（DEGENERATE_RTOL），当前无法判断 1,984 是“机制失败”还是“单卡口径差异”。

按“基线校准优先”的规则，先建立 **graphm4 的单卡参照**，再判定 v32。

## 复跑对象与约束

- 对象：`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq`（冻结欧氏 graphm4 基线）。
- 代码/输入/target 不改；单卡、`world_size=1`、micro-batch 1024、**grad accumulation 4 → global 4096**、1000 epochs、seed 42、KMeans `random_state=42`。
- 范围：Stage2 → SID 准入 → Stage3（单卡、per-rank 1024、150 epochs、beam 20、同轮 trace）→ Stage4 → R2。
- 重跑 **3 次**（同配置、不改 seed）；例外仅限本 Issue、仅限冻结基线、仅 3 次。
- 复跑前核对基线逐文件 SHA-256；target SHA 与 `graphm4.build_arrays` 一致。

## 产出

1. 三次的 hits、R@10、SID SHA、三层 collision、Stage4、R2；
2. 单卡基线范围 `min/median/max`，并单列四卡历史 `#495=2,306`（只披露）；
3. **`baseline_ref_single(graphm4) = 三次最高值`**；`S_single(graphm4) = 最高值 + 30`；
4. **复评**：
   - v32（1,984）、v31（1,925）、v29（1,940）、v28（1,824）、v20（2,372，四卡，披露）；
   - 明确哪些候选在**单卡参照**下是正/负；
5. 若 v32 ≥ `S_single` → 记为 v32 在单卡口径下成功；否则继续诊断。

## 边界

- 不改机制、不做多 seed（仅 3 次基线复跑）、不重训候选；
- 复跑结果只用于建立单卡参照，不用于挑选对候选有利的数字；
- 单卡与四卡的口径差异必须在报告中标注。

## 备注

- 这是继 #653（m3）与 #700（ffl）之后的第三个基线校准；graphm4 的单卡参照是后续所有 m4 候选的公平对照。
