## 背景：graphrecip 单卡参照已建立

`#952` graphrecip 单卡校准：

- 三次单卡基线 `2,092 / 1,869 / 1,791`；范围 1,791–2,092（span **301**）；
- **`baseline_ref_single = 2,092`；`S_single = 2,122`**；
- 四卡历史 `2,234.33 / v23 2,289 / #729 2,282 / #500 2,132` 只披露，不能作为单卡门槛。

m4/m3 的经验：**核形状比强度更关键**（m4 v32 对齐 v20 形状后达标；m3 v34 加 L2 门控后达标）。graphrecip 的四卡最好候选是 v23 `#844` = 2,289（`#729` 2,282 紧随）。因此 v35 应先白盒对齐 v23 的 recip 核形状，再按单卡 `S_single=2,122` 判定。

## 任务（诊断 + 实施，不训练）

1. **形状诊断**：
   - 读取 v23 `#844` 的候选树/目标（`results/research/issue844/...`、对应 stage2 目录）；
   - 与 v28/v32 形状逐项对比：score 权重（abs/norm/local）、amplitude（tanh/标准化/caps）、alpha-gated centering、caps、目标构造、标定输入；
   - 产出 `V23_VS_V32_RECIP.md`，列出“v23 有而 v32 没有”的具体项与数值影响。
2. **实施 v35**：
   - 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v35_rq`；
   - 恢复 v23 在 recip 上的核形状（允许改 score 权重、amplitude、alpha-gated centering、caps、目标构造细节）；
   - 零曲率/`g=0` → `K≡1` 且与冻结 `graphrecip.build_arrays` 逐位相等（含 `content_digest`）；
   - 禁止双核、模体分支、`#604` 特化、图曲率；`model/*.py` 逐字节一致；
   - 不得从 v23/任何已关闭候选复制文件；`graphcoord.py` 保持冻结基线版本。
3. **登记**：基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA。
4. **单测**：
   - 零曲率逐位等价；正定有界；去自环；`gradcheck`；零权重；同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - 容量感知 L1 守卫。
5. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

`V23_VS_V32_RECIP.md` + v35 实现 + 单测/smoke 齐全；目标/核形状与 v23 的 Procrustes 应显著缩小（目标 <0.05，或解释不可达）；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑 graphrecip v35（判定线 `S_single=2,122`）。

## 备注

- 单卡参照 span 301 很大，判定仍按单次正式结果，不讨论噪声，但报告中需标注基线跨度。
- graphrecip 之后最后评估 graphffl 的有向扩展。
