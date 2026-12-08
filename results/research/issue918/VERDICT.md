# Issue #918 VERDICT — K_geo v31 机制实施(第一段)

## 判定

**第一段 PASS(诊断结论为否定,机制按约束保持 v28)。**
白盒诊断证明:v28 与 #579 的目标构造链路**逐步骤一致**(把 #579 的权重喂进 v28 管线可复现 #579
目标,残差 `3e-11`);v28 vs #579 的坐标差 `0.5719`(sign-aligned)/ `0.5638`(Procrustes)完全来自
#579 的**被禁止的双核权重**(`K_- * K_+`,`beta_-=0.6374`,`beta_+=0.2677`)。
#749 的 `0.281` 是 v4 场景(权重与 #579 近乎逐点相等)下 stock `svds` 的退化子空间任意旋转;
把子空间规范化后与 #579 的差反而升到 `0.316`,因此它不是可对齐的构造缺陷。
按 Issue 的 fallback:记录原因、不做模体分支/双核,v31 保留 v28 核与构造,目标坐标与 v28 **逐位相等**。

## 验收对账

| # | 要求 | 结果 |
|---|---|---|
| C1 | 白盒诊断/TARGET_DIFF | `TARGET_DIFF.md` + `DIAGNOSIS.log` + `STABILITY.log`:逐步审计、管线复现 `1.8e-15`/`3e-11`、权重交换 `0.5638`、rank 16/32/64 = `0.311/0.564/0.527`、v4 0.281 归因与规范化反证 |
| C2 | 实现 v31 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v31_rq`;`score/caps/amplitude/kernel_value/weighted_adjacency` 与 v28 逐字节一致;构造未改(诊断无偏差) |
| C3 | 硬约束 | 纯流形 `c/g`;`K>0` 有界、零对角、对称;无模体分支/双核/`#604` 特化;`model/*.py` 4/4 逐字节一致 |
| C4 | 登记 | 16 源文件:15 恰同、1 修改(train)、8 新增;`COPY_MANIFEST`/`TREE_SHA256SUMS`/`MECHANISM_DIFF`;v31 目标 sha `8aaeb221…`,digest `b734d85a…`,valid 9,913;核权 `0.41830/1.0/1.70621/0.95098`;v31 vs #579 `0.5719`(见下方未满足项) |
| C5 | 单测/smoke | 机制+变异 **18 passed**(5 变异全检出);全量 **54 passed**;CPU gloo `DDP_OK world=4`;单卡 CUDA `CUDA_OK`(A100) |

## 未满足的期望(必须记录)

- Issue 预期“v31 目标与 #579 差异应显著小于 0.281”。实测 v31 vs #579 = `0.5719`(sign-aligned),
  **未达到**;原因是 v31 保留 v28 权重,与 #579 的 Pearson 仅 `-0.21`。要缩小该差只能引入
  #579 的双核(明确禁止)或 v4 式拟合标量映射(#749 已证明匹配边缘分布也追不回命中)。
- 因此本 Issue 以“诊断否定 + 合规实现 + 全部测试/smoke”结项,目标对齐留待后续核侧提案(需训练授权)。

## 目标

`results/research/issue918/graphwedge_geokernel_v31_coords.npz`
sha `8aaeb2217f065206f8055c604c3811c5702e258dbd932c2f056e6d98a692602d`,
digest `b734d85af9f7f0dbe3ce3511099028b2a4ae45a689654b9a96f2488f62fcdd46`,valid 9,913;
coords 与 v28 逐位相等(raw 仅 `svds` 浮点差异 `5.7e-14`)。
