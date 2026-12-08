## 背景：graphm3 单卡参照已建立，需按“形状优先”实施

`#943` graphm3 单卡校准：

- 三次单卡基线 `1,872 / 1,847 / 1,687`；范围 1,687–1,872（span 185，已超 150 阈值）；
- **`baseline_ref_single = 1,872`；`S_single = 1,902`**；
- 四卡历史 `2,301.33 / #488 2,468 / v23 2,414 / #579 2,366` 只披露，不能作为单卡门槛。

m4 的教训（#937/#938）：**核形状比核强度更关键**；v32 对齐 v20 形状后，单卡 1,984 ≥ S_single 1,975。graphm3 的已知最好四卡候选是 **v23 `#840` = 2,414**，因此 v33 应先白盒对齐 v23 的 m3 核形状，而不是直接套用 v28/v32 形状。

## 任务（白盒诊断 + 实施，不训练）

1. **形状诊断**：
   - 读取 v23 `#840` 的候选树/目标（`results/research/issue840/...`、对应 stage2 目录）；
   - 与 v28/v32 形状逐项对比：score 权重（abs/norm/local）、amplitude（tanh/标准化/caps）、caps、目标构造、标定输入；
   - 产出 `V23_VS_V32_M3.md`，列出“v23 有而 v32 没有”的具体项与数值影响。
2. **实施 v33**：
   - 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v33_rq`；
   - 恢复 v23 在 m3 上的核形状（允许改 score 权重、amplitude、caps、目标构造细节），保持 v28 家族约束；
   - 零曲率/`g=0` → `K≡1` 且与 `graphm3.build_arrays` 逐位相等；
   - 禁止双核、模体分支、`#604` 特化、图曲率；`model/*.py` 逐字节一致。
3. **登记**：基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA。
4. **单测**：
   - 零曲率逐位等价；正定有界；去自环；`gradcheck`；零权重；同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - 容量感知 L1 守卫。
5. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

`V23_VS_V32_M3.md` + v33 实现 + 单测/smoke 齐全；目标/核形状与 v23 的 Procrustes 应显著缩小（目标 <0.05，或解释不可达）；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑 graphm3 v33。

## 备注

- 单卡判定线：`S_single(graphm3)=1,902`；四卡 v23 2,414 只作披露。
- 继续按两段式推进；graphm3 之后 graphrecip，最后 graphffl。
