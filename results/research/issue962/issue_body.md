## 背景：graphffl 单卡参照已建立，需先做有向形状诊断

`#957` graphffl 单卡校准：

- 三次单卡基线 `2,049 / 1,925 / 1,766`；范围 1,766–2,049（span **283**）；
- **`baseline_ref_single = 2,049`；`S_single = 2,079`**；
- 四卡历史 `#700 2,279.00 / v23 2,292 / #683 2,321 / #498 2,304` 只披露，不能作为单卡门槛。

ffl 是**有向模体**，冻结基线用 `A_FFL = W + W^T` 对称化。四卡最好的 ffl 候选是 `#683`（有向 SVD 校正，2,321），其次是 v23（2,292）。按 m4/m3 的经验，v37 应先白盒诊断这些形状在 ffl 上的差异，再实施；不得直接套用无向核。

## 任务（诊断 + 实施，不训练）

1. **有向形状诊断**：
   - 读取 `#683`、v23 `#844` 与冻结 `graphffl.build_arrays` 的 ffl 目标/核形状；
   - 对比：有向矩阵如何对称化、score 权重（abs/norm/local）、amplitude、alpha-gated centering、caps、目标构造；
   - 产出 `FFL_SHAPE_DIAGNOSIS.md`，说明 `#683` 的 2,321 来自哪个具体形状项，以及能否在**无模体分支、无双核**的统一核中复现。
2. **实施 v37**：
   - 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v37_rq`；
   - 按诊断结果恢复 ffl 上最合适的形状（允许改 score 权重、amplitude、alpha-gated centering、caps、有向对称化方式）；
   - 零曲率/`g=0` → `K≡1` 且与冻结 `graphffl.build_arrays` 逐位相等（含 `content_digest`）；
   - 禁止双核、模体分支、`#604` 特化、图曲率；`model/*.py` 逐字节一致；不得从 `#683`/v23/任何已关闭候选复制文件。
3. **登记**：基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA。
4. **单测**：
   - 零曲率逐位等价；正定有界；去自环；`gradcheck`；零权重；同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - 容量感知 L1 守卫。
5. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

`FFL_SHAPE_DIAGNOSIS.md` + v37 实现 + 单测/smoke 齐全；目标/核形状与最佳 ffl 参照（`#683` 或 v23）的 Procrustes 应显著缩小（目标 <0.05，或解释不可达）；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑 graphffl v37（判定线 `S_single=2,079`）。

## 备注

- 单卡 span 283 很大，判定按单次正式结果，但报告中需标注基线跨度。
- graphffl 是最后一个模体；完成后汇总 5 模体的单卡口径结论。
