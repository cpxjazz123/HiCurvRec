## 背景：#971 v39 REFUTED，根因是“有向不对称”而非核幅度

`#971` v39 核强度阻尼 `K_eff = 1 + 0.5·(K_geo − 1)` 的谱秩诊断：

| 目标 | effective rank | top1 |
|---|---:|---:|
| v39（β=0.5） | **4.232544** | 2174.368 |
| v37（β=1） | 4.240253 | 2054.277 |
| 有向无权（诊断） | 4.245109 | 2296.472 |
| 冻结 #498（对称化） | **31.100766** | 1.486 |

- 阻尼把核拉向 1，谱反而更集中（top1 `2054 → 2174`），rank 低于 v37，H1 证伪；
- 根因已定位：**秩坍塌来自保留有向不对称**，不是核幅度。有向无权管线 rank 也只有 4.2451；只有冻结的 `A = W + Wᵀ` 对称化才得到 31.10；
- 因此 v40 改**目标构造**：先把核加权后的有向 FFL 对称化，再走冻结的扩散/SVD 管线，而不是继续调核幅度。

## 机制：对称化曲率目标

- 取冻结 `graphffl.ffl_adjacency` 的有向 `w`，逐条有向边乘 v37 核 `K_geo`（同一标定：gain `0.19803038547465807`，曲率 `c=(0.600009,0.375235,0.601755,0.294187)`）→ `out`；
- 对称化：`a_k = out + out^T`（CSR，零对角，去零，保留冻结的排序/规范化规则）；
- 冻结管线：`d = a_k·1`，`S = D^-1/2 a_k D^-1/2`，`G = S + 0.5·S²`，rank-32 SVD，按 `d>0` 标准化；
- **零曲率**：`g=0` → `out=w` → `a_k = w + w^T = A` → 与冻结 `graphffl.build_arrays` **逐位相等（含 `content_digest`）**；
- **g>0**：目标为对称算子（`asymmetric_edges=0`），valid 预期为冻结的 **7,432**；effective rank 预期接近 **31.1**，关闭条件要求 **rank > 10**（并如实报告精确值）；
- 不引入模体分支、双核、`#604` 头、图曲率；`model/*.py` 逐字节一致。

## 任务（实施 + 诊断 + 单测，不训练）

1. **复制起点**：从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` 逐文件复制到 `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v40_rq`；登记基线 Git SHA、复制清单、逐文件 SHA-256；`copied_from_v37_or_closed_candidate: false`。
2. **核与目标**：实现 v37 核数学 + 对称化目标；不得从 v37/v38/v39、`#683`、v23、`_archive/`、`graphcoord_curvature/` 或任何已关闭候选复制文件（只读参考允许）。
3. **诊断**：报告 target sha/digest、valid/motif edges、`asymmetric_edges`（应为 0）、核 min/q50/max/mean、`K<1` 占比、effective rank；要求 **rank > 10**。
4. **单测**：
   - `g=0` 逐位等价冻结 builder（含 digest）；对称性（`a_k == a_k^T`）；正定有界；去自环；
   - `curvdiff` 曲率参数 `gradcheck` 非零；零权重等价；同度拓扑对照；**5+ 变异检出**；
   - CPU gloo DDP smoke `world_size=4`；单卡 CUDA smoke；容量感知 L1 守卫（`L1_norm`/`L1_unique`）。
5. **严禁**：本 Issue 不得启动 Stage2、SID 导出/准入、Stage3 或 Stage4。

## 关闭条件

实现 + 单测 + smoke 齐全；`g=0` 逐位等价；对称目标有效秩 **>10** 且已记录；关闭后白盒审查，零缺陷才签发第二段单卡 `global=4096` 实跑，判定线 `S_single=2,079`（baseline `2,049`，span 283）。

## 备注

- 这是 ffl 的第四个也是最后一个机制尝试：v37 有向形状、v38 有向 + L2 监督、v39 核阻尼、v40 对称化目标；
- 若 v40 仍无法恢复谱秩或单卡实跑仍负，ffl 线判定耗尽，随后做 5 模体单卡最终收口；
- 不做 β/γ 扫描、重复运行、多 seed 或消融；报告中标注单卡 baseline span 283 与 `+30` 余量的关系。
