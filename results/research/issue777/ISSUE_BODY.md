## 背景与五模体统一收敛目标

截至 `#774`，5 个模体已分别在 $K_{\mathrm{geo}}$ 路线上超越各自基线门槛：
- `graphwedge`（v5 `#751`）：**`2,541`**（`+90` vs `2,451`，R2 `391`）
- `graphm4`（v5 `#754`）：**`2,368`**（`+62` vs `2,306`，R2 `392`）
- `graphm3`（v7 `#763`）：**`2,377`**（`+75.67` vs `2,301.33`，超专家 `#579` `+11`，R2 `396`）
- `graphrecip`（v9 `#772`）：**`2,266`**（`+31.67` vs `2,234.33`，R2 `400`）
- `graphffl`（v9 有向扩展 `#774`）：本地已完成 Stage2（collision `0.024995`）、Stage3（`test_recall@10 = 0.098377`，`≈ 2,437 / 24,772`，**`+158` vs `2,279.00`**）与 Stage4 `PASS`（按 owner 要求以 `NOT_PLANNED` 结束收尾）。

当前唯一需要补齐的是**跨模体公式完全同构**：此前 `wedge`/`m4` 使用依赖 257-knot 查表的 `v5`，`m3` 使用 `v7`，而 `recip`/`ffl` 使用了**完全解析、无查表依赖且连续光滑的 `v9` 公式**：
$$z = \sum_{k=1}^{4} \frac{c_k}{\sum_j |c_j|}\left(1 - r_k^2\right) + 0.5\left(1 - \frac{1}{4}\sum_{k=1}^{4} r_k^2\right),\quad K_{\mathrm{geo,v9}} = \exp\big(g \cdot \tanh(z)\big)$$
本轮起以 **`v9` + 稳定 SVD** 作为唯一统一公式，从 `graphwedge` 开始做**同公式全模体统一核验**（同时也检验无查表 `v9` + 稳定 SVD 在 `graphwedge` 上能否进一步逼近 `#579` `2,610`）。

## 两段式工作流声明（本 Issue 严禁启动训练）

本 Issue 为**第一段：纯机制实施与单测 Issue**：
- **严禁在本 Issue 内启动 Stage2、SID 导出/准入、Stage3 或 Stage4 训练**；
- 仅完成代码实施、稳定 SVD 与 `geokernel_v9` 适配、全部数学约束单测与 `world_size=4` DDP smoke，关闭后由定时任务白盒审过，再另行签发第二段实跑授权 Issue。

## 实施范围与硬性规范

- **复制起点**：直接从 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` 逐文件复制新建 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`（严禁从 `_archive/`、`graphcoord_curvature/` 或任何已关闭候选复制）。
- **零手调同构实现**：
  - 原样复用 `#770` `K_geo v9` 解析公式（`NORM_WEIGHT = 0.5`、`f = np.tanh(z)`、`K = exp(g * f)`，彻底去除 257-knot 查表）与 `#751` 稳定 SVD `zero_diag.py`；
  - 仅使用 `graphwedge` 冻结 `curvdiff` 标定（`results/research/issue572/motif_wedge_curvdiff_coords.npz` 与 `curvdiff_stats.json`，`zero_curvature` 口径）；
  - `model/*.py` 与 `graphcoord/TIGER_2018_graphwedge_rq/model/*.py` 逐字节一致；禁止模体分支、禁止双核重写、禁止 `+1` 正交头、禁止图曲率。

## 第一段验收清单（仅实施与单测，严禁训练）

1. **目录、基线与校验登记**
   - 登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff；
   - 注意使用规范 `target_identity.json` 键名（`path` / `sha256` 及实际 `c/Σ|c|` 权重），避免 `#774` 出现过的旧键名兼容问题。
2. **三条硬性数学约束核验**
   - **零曲率严格退化**：$\sum_j |c_j| = 0$ 或 $g = 0$ 时，显式返回 $K \equiv 1$ 且与 `GW.build_arrays` 逐位等价；
   - **纯流形曲率驱动**：`c` 与 `g` 仅来自 `graphwedge` 冻结 `curvdiff` 标定；
   - **连续性与正定性**：$K > 0$ 且有界有限，零对角对称化，穿零连续性（`+1e-6 → -1e-6` 无跳变）。
3. **单元测试与 DDP Smoke**
   - 通过全部单元测试（逐位等价零曲率、穿零连续性、混合符号兼容、入口去自环、同度拓扑对照、`curvdiff` `gradcheck` 非零、零权重等价、稳定 SVD 扰动测试）以及真实 `world_size=4` DDP smoke。
4. **明确禁止项**
   - **禁止在本 Issue 中运行 Stage2（1000 epochs）、SID 导出/准入、Stage3（T5 150 epochs）或 Stage4**；完成上述 1–3 项后直接关闭本 Issue。

