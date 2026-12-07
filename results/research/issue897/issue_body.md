## 严正流程约束（两段式第一段）
- **严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**；完成实施与全部只读/DDP smoke 单测后即提交并关闭本 Issue，等待定时任务白盒审查关通过后再签发第二段实跑授权。
- **复制起点规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制至 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq`，严禁从 `_archive/`、`graphcoord_curvature/` 或任何已关闭候选复制。
- **`model/*.py` 零改动**：必须与冻结欧氏基线逐字节一致。
- **硬禁止**：禁用 `beh` 监督；完全移除普通全图共现扩散坐标；禁止用图曲率（Forman/Ollivier-Ricci/度数/三角闭合度/Jaccard 重叠阻尼）推导或初始化 `c`；禁止模体分支、禁止写死固定曲率或双核代数重写（`K_- * K_+`）。

## 动机与诊断依据
- 在 `K_geo v23`（`#855`）中，当负曲率比例接近 `ASYMMETRY_REF = 0.141842` 时，非对称线性截断 `m_asym = clip(-0.27813 + 0.26995 * z, -4.51394, 0.50510)` 将中位数边压低至 `K < 1`（`q50 ≈ 0.808`）并把正侧增强上限锁死在 `exp(gain * 0.505)`（`K_max ≈ 1.048`，增强边占比仅 ~2.56%），限制了 `graphwedge`（`2,497` vs `#604 2,611`）等高负曲率模体的增益空间；同时 `0.265..0.285` 窄带阈值会硬清零 `s_abs`。

## 机制公式（K_geo v27 统一纯流形核，无模体分支）
仅依赖纯流形标定参数 `c`、`gain` 与块测地距离 `blocks`（中位数 `sigmas`）：
1. **连续流形统计量**：`nm = sum(max(-c, 0)) / (sum(|c|) + 1e-30)`，`aniso = std(|c|) / mean(|c|)`，`blend = tanh(2 * nm)`。
2. **连续评分 `score(blocks, sigmas, c)`**：
   - `scale = (1 - nm) * q50(d_full) + nm * q35(d_full)`，`s_abs = 1 - (d_full / (scale + 1e-12))^2`；
   - `s_global = 1 - mean((b / s)^2)`；
   - `w_loc = (1 - blend) * (c / sum(|c|)) + blend * (|c| / sum(|c|))`，`s_local = sum(w_loc * (1 - (b / s)^2))`；
   - `z = (1 / (1 + aniso)) * s_abs + 0.5 * s_global + (0.5 + 0.5 * blend) * s_local`（全程保留 `s_abs`，无窄带突变清零）。
3. **中位数中性非对称饱和幅值**：
   - `u = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)`（确保中位数边 `K_geo = 1.0`）；
   - `cap_pos = 1.5 + 0.5 * tanh(aniso)`，`cap_neg = 2.0 + 1.5 * nm`；
   - `amp = cap_pos * tanh(max(u, 0) / cap_pos) + cap_neg * tanh(min(u, 0) / cap_neg)`；
   - `K_geo = exp(clip(gain * amp, -50, 50))`；当 `sum(|c|) == 0` 或 `gain == 0` 时显式返回 `K_geo ≡ 1.0`。

## 第一段标准验收清单（严禁训练）
1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff；
2. 写清机制公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性；
3. 通过全部单测：
   - 零曲率等价（`sum|c_j|=0 => K≡1` 误差 `<1e-12` 且与欧氏 `build_arrays` 逐位相等）；
   - 全正与混合符号曲率兼容单测；
   - 入口去自环与显式零对角对称化（`(A - A^T).nnz == 0`）；
   - 同度拓扑对照；
   - `curvdiff` 曲率参数 `gradcheck` 非零；
   - 零权重等价；
   - 真实 `world_size=4` DDP smoke 测试。
