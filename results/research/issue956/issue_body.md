## 背景：#955 第一段零缺陷，v36 已对齐 v23 的 k=64 目标（Procrustes 1.13e-13）

- 诊断：冻结 k=32 的 rank 4–31 是 28 维近退化组，组内基任意旋转；v23 用 k=64 + `DEGENERATE_RTOL=0.01` 规范化后截断，得到固定基。k=32 目标 vs v23 Procrustes 0.932412；k=64 规范化后 **1.13e-13**。
- v36：`graphcoord.py` 与冻结基线逐字节相同（`1bed2b3f…`）；新增 `k64_coords.py`（k=64 + 退化子空间规范化）；核沿用 v35/v23；`model/*.py` 4/4 一致；`closed_candidate_files_retained=[]`。
- 对齐：valid/edges `2,052 / 7,156`；raw 最大差 4.24e-13；Procrustes(v36, v23) **1.13e-13**。
- 零曲率：`g=0` 使用 k=64 build，与 v36 builder 逐位相等；与 v23 k=64 在 float32 精度内一致（4.24e-13）。
- 验证：64 全量、6/6 变异、CPU gloo `world=4`、单卡 CUDA smoke。
- **锁定实施 SHA：`332480fe3828`**（`29fe8a30606a` 仅记录）。禁止修改核心机制逻辑。

## 授权范围（单卡政策，本 Issue 含基线对照）

### Part A：k=64 欧氏基线对照（3 次）
- 使用同一锁定代码，**强制 `g=0`**（`K≡1`，k=64 欧氏目标），Stage2 单卡、batch 1024 × accum 4 → global 4096、1000 epochs、seed 42、KMeans 42；Stage3 单卡/150 epochs/beam 20；Stage4/R2。
- 3 次同配置、不改 seed；例外仅限本 Issue、仅限该 k=64 欧氏基线、仅 3 次。
- 产出：三次 hits、R@10、SID SHA、L1/L2/L3 collision、L1_unique/L1_norm、Stage4、R2。
- **`baseline_ref_single(k64) = 三次最高值`；`S_single(k64) = 最高值 + 30`**。
- 冻结 k=32 的 `2,092 / S 2,122` 只披露，不作为本 Issue 门槛。

### Part B：v36 候选（1 次）
- 同一锁定代码，使用真实 gain；Stage2 单卡、batch 1024 × accum 4 → global 4096、1000 epochs、seed 42、KMeans 42。
- SID 准入（容量感知守卫：`L1_norm>0.5` 或 `L1_unique<0.5K` → COLLAPSE）。
- Stage3 单卡/150 epochs/beam 20/同轮 trace；Stage4 PASS + R2。
- 产出：SID SHA、三层 collision、L1_unique/L1_norm、核权分布、Stage3 指标、Stage4、R2。

## 报告与判定

- 同 24,772 行报告 v36 与 3 次 k=64 基线的配对差、行级互换、L1/L2/L3/full-SID 首失、条件存活、`er`、逐层零命中占比；
- 对照 `baseline_ref_single(k64)`、`S_single(k64)`；四卡 v23 `2,289`、冻结 k=32 `2,092` 只披露；
- `base_rq=2,093`、`R2 163=2,550`、`R2 123=2,566`；
- **判定**：零缺陷 + 守卫 OK：
  - `v36 ≥ S_single(k64)` → graphrecip 达标，最后评估 graphffl；
  - `baseline_ref_single(k64) ≤ v36 < S_single(k64)` → 部分提升；
  - `v36 < baseline_ref_single(k64)` → 负结果，继续诊断；
- 守卫 COLLAPSE → 不计入机制判定；
- 单卡 `global≠4096` 必须标注口径差异。

## 硬禁止

- 不得修改锁定 SHA 的核心机制；不得双核、模体分支、`#604` 特化、图曲率、`beh`；
- 不得从 v23/任何已关闭候选复制文件；
- 不得做多 seed（Part A 的 3 次基线复跑例外）、置换/消融。
