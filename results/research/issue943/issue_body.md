## 背景：graphm4 v32 在单卡参照下达标；进入 graphm3 前先建立单卡参照

`#940` 已完成 graphm4 单卡校准：

- 三次单卡基线 `1,945 / 1,820 / 1,943`；`baseline_ref_single=1,945`、`S_single=1,975`；
- 四卡历史 `2,306` 只披露；单卡 accum 口径本身把基线拉低约 361；
- **v32 = 1,984 ≥ S_single 1,975（+9）→ POSITIVE**；v29 1,940、v31 1,925、v28 1,824 均为负。

因此 graphm4 的 v32 迁移在单卡口径下成立。按同一比较规范，迁移到 graphm3 之前必须先建立 **graphm3 的单卡参照**；四卡 `2,301.33` 与 v23 `2,414` 不能直接用于判定单卡候选。

## 复跑对象与约束

- 对象：`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`（冻结欧氏 graphm3 基线）。
- 代码/输入/target 不改；单卡、`world_size=1`、micro-batch 1024、**grad accumulation 4 → global 4096**、1000 epochs、seed 42、KMeans `random_state=42`。
- 范围：Stage2 → SID 准入 → Stage3（单卡、per-rank 1024、150 epochs、beam 20、同轮 trace）→ Stage4 → R2。
- 重跑 **3 次**（同配置、不改 seed）；例外仅限本 Issue、仅限冻结基线、仅 3 次。
- 复跑前核对基线逐文件 SHA-256 与 target SHA（`#488` 冻结 target）。

## 产出

1. 三次的 hits、R@10、SID SHA、三层 collision、L1_unique/L1_norm、Stage4、R2；
2. 单卡范围 `min/median/max`，并单列四卡历史 `2,301.33`（`#653`）与 `#488=2,468`（仅披露）；
3. **`baseline_ref_single(graphm3) = 三次最高值`**；`S_single(graphm3) = 最高值 + 30`；
4. 复评（若已有单卡候选）：
   - 后续 graphm3 候选（v23/v28 形状）必须用 `S_single` 判定；
   - 四卡 v23 `2,414` 与 `#579=2,366` 只作披露。

## 边界

- 不改机制、不做多 seed（仅 3 次基线复跑）、不重训候选；
- 复跑结果只用于建立单卡参照，不用于挑选对候选有利的数字；
- 单卡与四卡口径差异必须在报告中标注。

## 备注

- 这是继 m3（#653，四卡）、ffl（#700，四卡）、m4（#940，单卡）之后的第四个基线校准；graphm3 的单卡参照是后续 m3 候选的公平对照。
