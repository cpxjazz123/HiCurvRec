## 严正流程约束（两段式第一段）
- **严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**；完成实施与全部只读/DDP smoke 单测后即提交并关闭本 Issue，等待定时任务白盒审查关通过后再签发第二段实跑授权。
- **复制起点规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制至 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v30_rq`，严禁从 `_archive/`、`graphcoord_curvature/`、`v27`/`v28`/`v29` 或任何已关闭候选复制。
- **`model/*.py` 零改动**：必须与冻结欧氏基线逐字节一致。
- **硬禁止**：禁用 `beh` 监督；完全移除普通全图共现扩散坐标；禁止用图曲率（Forman/Ollivier-Ricci/度数/三角闭合度/Jaccard 重叠阻尼）推导或初始化 `c`；禁止模体分支、禁止写死固定曲率或双核代数重写（`K_- * K_+`）。

## 诊断依据（基于 #901 v28 2,573 vs #903 v29 2,402 定量对照）
- **关键因果发现**：
  - `#901`（`v28`，`1 - r` 评分，`kernel_min=0.4183 / max=1.7062 / mean=0.9510`）：`l1_hard_er = 20.5609`、L1 首失 `11,795`，取得 **`2,573`（超越 `R2 163 2,550` 与 `R2 123 2,566`）**；
  - `#903`（`v29`，`log_ratio` 评分，`kernel_min=0.4624 / max=2.2723 / mean=1.0285`）：正侧尖峰 `2.2723` 与弱阻尼 `0.4624` 导致 `l1_hard_er` 跌至 `17.7104`、L1 首失恶化 `+717`（`12,512`），最终仅 `2,402`（`FAIL`）。
  - 结论：**L1 粗聚类存活由平滑近邻（`1 - r`、`kernel_max ≈ 1.65–1.75`）与充分的远距跨簇阻尼（`kernel_mean < 0.95`）共同驱动；过高正侧尖峰破坏 `l1_hard_er`。**

## 机制公式（K_geo v30 稳峰强阻尼统一纯流形核，无模体分支）
仅依赖纯流形标定参数 `c`、`gain` 与块测地距离 `blocks`（中位数 `sigmas`）：
1. **保留 `v28` 已验证的 `1 - r` 与非负曲率模长加权评分**：
   - `nm = sum(max(-c, 0)) / (sum(|c|) + 1e-30)`，`aniso = std(|c|) / mean(|c|)`，`blend = tanh(2 * nm)`；
   - `scale = (1 - nm) * q50(d_full) + nm * q35(d_full)`，`s_abs = 1 - (d_full / (scale + 1e-12))^2`；
   - `s_global = 1 - mean((b / s)^2)`；
   - `w_loc = |c| / (sum(|c|) + 1e-30)`，`s_local = sum(w_loc * (1 - (b / s)^2))`；
   - `z = (1 / (1 + aniso)) * s_abs + 0.5 * s_global + (0.5 + 0.5 * blend) * s_local`。
2. **稳峰强阻尼中位数中性饱和（护 L1 有效秩 + 强化簇间去噪）**：
   - `u = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)`（确保中位数边 `K_geo = 1.0`）；
   - `cap_pos = 1.85 + 0.35 * tanh(aniso)`（稳住正侧峰值不过冲，保护 `l1_hard_er`）；
   - `cap_neg = 2.60 + 1.60 * nm`（强化远距跨簇边阻尼，提升簇间分离度）；
   - `amp = cap_pos * tanh(max(u, 0) / cap_pos) + cap_neg * tanh(min(u, 0) / cap_neg)`；
   - `K_geo = exp(clip(gain * amp, -50, 50))`；当 `sum(|c|) == 0` 或 `gain == 0` 时显式返回 `K_geo ≡ 1.0`。

## 第一段标准验收清单（严禁训练）
1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff；
2. 写清机制公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性；
3. 通过全部单测：零曲率 `K≡1` 与欧氏 `build_arrays` 逐位相等、全正/混合符号兼容、去自环与显式对称、同度拓扑对照、`curvdiff` `gradcheck` 非零、零权重等价、真实 `world_size=4` DDP smoke。
