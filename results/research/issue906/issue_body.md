## 严正流程约束（两段式第一段）
- **严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**；完成实施与全部只读/DDP smoke 单测后即提交并关闭本 Issue，等待定时任务白盒审查关通过后再签发第二段实跑授权。
- **复制起点规范**：必须直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq` 逐文件复制至 `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq`，严禁从 `_archive/`、`graphcoord_curvature/`、`graphwedge` 或任何已关闭候选复制。
- **`model/*.py` 零改动**：必须与冻结欧氏基线 `graphcoord/TIGER_2018_graphm4_rq/model/*.py` 逐字节一致。
- **硬禁止**：禁用 `beh` 监督；完全移除普通全图共现扩散坐标；禁止用图曲率推导或初始化 `c`；禁止模体分支、禁止写死固定曲率或双核代数重写（`K_- * K_+`）。

## 迁移依据（基于 graphwedge v27/v28/v29/v30 消融定论）
- 在 `graphwedge` 上四轮实跑对比：`v27 = 2,537`、**`v28 = 2,573`（`+122` vs `#501 2,451`、`+76` vs `v22 2,497`，超越 `R2 163 2,550` 与 `R2 123 2,566`，Stage4 `PASS`、R2 `440`）**、`v29 = 2,402`（`FAIL`）、`v30 = 2,515`；
- `v28` 已充分逼近旧双核并验证为 `graphwedge` 最优统一核。现锁定 `v28` 零手调统一公式（与 `#900`/`#901` 逐公式一致，仅绑定 `graphm4` 自身冻结流形标定 `c` / `gain` 与 `graphm4` 邻接），按 `graphm4 → graphm3 → graphrecip → graphffl` 顺序推进横向迁移。

## 机制公式（与 #900 K_geo v28 完全一致，零模体分支、零手调参数）
1. `nm = sum(max(-c, 0)) / (sum(|c|) + 1e-30)`，`aniso = std(|c|) / mean(|c|)`，`blend = tanh(2 * nm)`；
2. `scale = (1 - nm) * q50(d_full) + nm * q35(d_full)`，`s_abs = 1 - (d_full / (scale + 1e-12))^2`，`s_global = 1 - mean((b / s)^2)`，`w_loc = |c| / (sum(|c|) + 1e-30)`，`s_local = sum(w_loc * (1 - (b / s)^2))`；
3. `z = (1 / (1 + aniso)) * s_abs + 0.5 * s_global + (0.5 + 0.5 * blend) * s_local`；
4. `u = (z - median(z)) / max(IQR(z) / 1.349, 1e-6)`，`cap_pos = 2.0 + 0.5 * tanh(aniso)`，`cap_neg = 2.0 + 1.5 * nm`；
5. `amp = cap_pos * tanh(max(u, 0) / cap_pos) + cap_neg * tanh(min(u, 0) / cap_neg)`，`K_geo = exp(clip(gain * amp, -50, 50))`；当 `sum(|c|) == 0` 或 `gain == 0` 时显式返回 `K_geo ≡ 1.0`。

## 第一段标准验收清单（严禁训练）
1. 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff；
2. 写清机制公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性，并核对 `score/caps/amplitude/kernel_value` 与 `graphwedge v28`（`7e5d0decac`）逐位一致；
3. 通过全部单测：零曲率 `K≡1` 与欧氏 `build_arrays` 逐位相等、全正/混合符号兼容、去自环与显式对称、同度拓扑对照、`curvdiff` `gradcheck` 非零、零权重等价、真实 `world_size=4` DDP smoke。
