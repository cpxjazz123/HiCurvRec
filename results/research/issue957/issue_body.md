## 背景：graphm4、graphm3 已达单卡标准；graphrecip 判定负例；进入最后一个模体 graphffl

- `graphm4`：v32 = 1,984 ≥ `S_single=1,975`（+9）✅
- `graphm3`：v34 = 1,982 ≥ `S_single=1,902`（+80）✅
- `graphrecip`：v35 1,822（k=32 目标，lineage 负）；v36 1,931（k=64 目标）仍比 k=64 基线 `2,225` 低 **294**，核重加权抵消了规范化收益 → **单卡口径负例，接受并记录**。
- 最后 `graphffl`：四卡基线 `#700=2,279.00`、v23 `2,292`、`#683 2,321`；单卡参照尚未建立。

按单卡比较规范，先建 graphffl 的冻结基线单卡参照，再实施/实跑 ffl 候选。

## 复跑对象与约束

- 对象：`stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`（冻结欧氏 graphffl 基线）。
- 代码/输入/target 不改；单卡、`world_size=1`、micro-batch 1024、**grad accumulation 4 → global 4096**、1000 epochs、seed 42、KMeans `random_state=42`。
- 范围：Stage2 → SID 准入 → Stage3（单卡、per-rank 1024、150 epochs、beam 20、同轮 trace）→ Stage4 → R2。
- 重跑 **3 次**（同配置、不改 seed）；例外仅限本 Issue、仅限冻结基线、仅 3 次。
- 复跑前核对基线逐文件 SHA-256 与 target SHA（`#498` 冻结 target）。

## 产出

1. 三次的 hits、R@10、SID SHA、三层 collision、L1_unique/L1_norm、Stage4、R2；
2. 单卡范围 `min/median/max`，并单列四卡历史 `2,279.00`、v23 `2,292`、`#683 2,321`、`#498 2,304`（仅披露）；
3. **`baseline_ref_single(graphffl) = 三次最高值`**；`S_single(graphffl) = 最高值 + 30`；
4. 后续 ffl 候选一律用 `S_single` 判定；四卡数字只披露。

## 边界

- 不改机制、不做多 seed（仅 3 次基线复跑）、不重训候选；
- 复跑结果只用于建立单卡参照，不用于挑选对候选有利的数字；
- 单卡与四卡口径差异必须在报告中标注。

## 备注

- 这是第六个基线校准（m3 四卡 #653、ffl 四卡 #700、m4 单卡 #940、m3 单卡 #943、recip 单卡 #952、ffl 单卡本 Issue）。
- graphffl 是有向模体，后续候选需先做形状/有向适配诊断，再按两段式实跑。
