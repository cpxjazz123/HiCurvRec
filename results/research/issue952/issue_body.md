## 背景：graphm4、graphm3 已在单卡参照下达标，进入 graphrecip 前先建参照

- `graphm4`：v32 = 1,984 ≥ `S_single=1,975`（+9）→ 单卡达标；
- `graphm3`：v34 = **1,982 ≥ `S_single=1,902`（+80）**，比 v33 高 94、比单卡基线最高值高 110 → **ADOPTED**；
- 下一站 `graphrecip`：四卡基线 `2,234.33`、四卡 v23 `2,289`、`#729 2,282`；单卡参照尚未建立。

按单卡比较规范，先建 graphrecip 的冻结基线单卡参照，再实施/实跑 recip 候选。

## 复跑对象与约束

- 对象：`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`（冻结欧氏 graphrecip 基线）。
- 代码/输入/target 不改；单卡、`world_size=1`、micro-batch 1024、**grad accumulation 4 → global 4096**、1000 epochs、seed 42、KMeans `random_state=42`。
- 范围：Stage2 → SID 准入 → Stage3（单卡、per-rank 1024、150 epochs、beam 20、同轮 trace）→ Stage4 → R2。
- 重跑 **3 次**（同配置、不改 seed）；例外仅限本 Issue、仅限冻结基线、仅 3 次。
- 复跑前核对基线逐文件 SHA-256 与 target SHA（`#500` 冻结 target）。

## 产出

1. 三次的 hits、R@10、SID SHA、三层 collision、L1_unique/L1_norm、Stage4、R2；
2. 单卡范围 `min/median/max`，并单列四卡历史 `2,234.33`、v23 `2,289`、`#729 2,282`、`#500 2,132`（仅披露）；
3. **`baseline_ref_single(graphrecip) = 三次最高值`**；`S_single(graphrecip) = 最高值 + 30`；
4. 后续 recip 候选一律用 `S_single` 判定；四卡数字只披露。

## 边界

- 不改机制、不做多 seed（仅 3 次基线复跑）、不重训候选；
- 复跑结果只用于建立单卡参照，不用于挑选对候选有利的数字；
- 单卡与四卡口径差异必须在报告中标注。

## 备注

- 这是第五个基线校准（m3 四卡 #653、ffl 四卡 #700、m4 单卡 #940、m3 单卡 #943）。
- graphrecip 之后最后评估 graphffl 的有向扩展。
