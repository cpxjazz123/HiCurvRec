## 背景：v28 已是最优统一核，v31–v35 均未超越；graphwedge 锁定 v28

`graphwedge` 上统一核的完整证据：

- v28 `#901` = **2,573**（`+122` vs `baseline_ref 2,451`，R2 440，Stage4 PASS）——目前最好；
- v31 `#918` = 与 v28 逐位相同（构造诊断证伪）；
- v32 `#919` = 范围 1.378×，未实跑（不足）；
- v33 `#922` = 1,770（K max 6.28，范围 5.465×）；
- v34 `#923` = 单边，范围 1.487×，未实跑；
- v35 `#925` = 1,905（双侧 1.304%，范围 2.907×）。

因此按“尽量靠近旧双核后锁定”的原则，**graphwedge 锁定 v28（2,573，+122）**，不再用 v31–v35 继续迭代；恢复横向迁移，第一个模体 `graphm4`。

### 同时修正一个诊断缺陷：L1 守卫容量盲

- 256 个 L1 码 / 9,922 个商品，L1 collision 的理论下限是 `1 − 256/9922 = 0.9742`；
- 健康 v28 的 L1 是 `0.975207`，v35 是 `0.975005`，**都接近下限**，并非“坍缩到单一码”；
- 旧守卫 `L1>0.5` 会把所有健康 run 判成 collapse（D1 缺陷）；
- 新守卫必须用**容量归一化**：`L1_norm = (L1_collision − (1 − K/N)) / (K/N)`，`K=256`、`N=9922`；`L1_norm > 0.5` 或 `L1_unique < 0.5*K` 才判 collapse。

## 任务（只实施，不训练）

1. 从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq`；登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；`model/*.py` 逐字节一致。
2. **原样移植 v28 核**（`score/caps/amplitude/kernel_value/weighted_adjacency`，不得改公式、不得加模体分支/双核/`#604` 特化）；`c/g` 仅来自 `graphm4` 的流形标定（issue553，全正曲率 → 负组为空）。
3. 目标构造沿用 v28 管线；零曲率/零增益 `K≡1` 与 `graphm4.build_arrays` 逐位相等。
4. 实现**容量感知 L1 守卫**（训练后统计检查，不改训练核心）：
   - 输入 L1 collision、L1 unique、K、N；
   - 输出 `L1_norm` 与 `COLLAPSE/OK`；
   - 用 v28（wedge）与 v35 的已知统计做回归测试，必须判 OK。
5. 单测：
   - 零曲率逐位等价；正定有界；去自环；`gradcheck`；零权重；同度拓扑；
   - 5+ 变异检出；CPU gloo DDP `world=4` + 单卡 CUDA smoke；
   - 守卫单测：容量下限附近判 OK，真正的单码坍缩（L1_unique=1）判 COLLAPSE。
6. **严禁** Stage2/SID 准入/Stage3/Stage4。

## 关闭条件

实现 + 单测/smoke + 守卫回归测试齐全即可关闭；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑 graphm4 v28。

## 备注

- graphm4 的 v28 此前只有 `#909` 的单卡 `global=1024` 结果（1,770），口径不可比；本 Issue 实施完成后按单卡 `global=4096` 重跑。
- graphwedge 锁定 v28 的决定写入定时任务；后续 graphm3/graphrecip 也用同一 v28 核。
