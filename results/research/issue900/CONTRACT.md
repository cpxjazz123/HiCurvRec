# Issue #900 CONTRACT — K_geo v28 非负曲率模长加权与高动态范围统一核（graphwedge，第一段：机制实施，禁训）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #900 |
| 标题 | 【图结构监督迭代】第一段：机制实施（严禁启动 Stage2/3 训练）— K_geo v28 非负曲率模长加权与高动态范围统一核（graphwedge 先行，TIGER_2018_graphwedge_geokernel_v28_rq） |
| 正文 sha256 | `a0a77088d2023f9d411adcbc3bf980727a99e72fa7527ebd60c9e54dafe988c7` |
| `issue_body.md` | `results/research/issue900/issue_body.md`（3447 bytes） |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（唯一允许起点；严禁 v27/归档/已关闭候选） |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v28_rq` |

## 1. 模式与训练判定

- **第一阶段，严禁训练**：不启动 Stage2、SID 导出/准入、Stage3、Stage4；不调用 `stage2_start`/`stage3_start`/`launcher.launch`。
- **`model/*.py` 零改动**：与复制起点逐字节一致。
- **硬禁止**：`beh` 监督、全图共现扩散坐标、由图曲率推导/初始化 `c`、模体分支、写死固定曲率、`K_- * K_+`。
- `INFRA_MODE = FROZEN`；新增仅目标树与 `results/research/issue900/`。
- 机制修改范围：graphcoord 机制支持模块、trainer 接线、机制测试；不触碰 `model/`。

## 2. 验收清单

| 编号 | 原文要求 | 判据 | 阈值 | 输出 |
|---|---|---|---|---|
| C1 | 基线 Git SHA、复制清单、逐文件 SHA-256、机制 diff、冻结输入 SHA；model 零 diff | `COPY_MANIFEST.json`、`MECHANISM_DIFF.diff`、`TREE_SHA256SUMS.txt` | 16 源文件登记；model 4/4 零 diff | `results/research/issue900/` |
| C2 | 机制公式、纯流形 `c`、零曲率严格退化与正定有界性 | `MECHANISM.md` + 代码；`sum|c|=0` 或 `gain=0` → `K≡1`（<1e-12）；`K>0` 有限且有界 | 公式逐项一致；无模体分支/查表/固定曲率 | 目标树 |
| C3 | 全部单测 | pytest：零曲率与欧氏 `build_arrays` 逐位相等、全正/混合符号、去自环与 `(A-Aᵀ).nnz==0`、同度拓扑、`curvdiff` gradcheck 非零、零权重等价、公式复算 | 0 failed / 0 skipped | `PYTEST_KERNEL.log`、`PYTEST_FULL.log` |
| C4 | 真实 `world_size=4` DDP smoke | 4 进程 gloo 前反向 + all-reduce | 全部 exit 0，`DDP_OK world=4` | `DDP_SMOKE.log` |
| C5 | 无训练/越界 | 无 Stage2/3 启动；无 beh/共现；无结果目录 | 检查通过 | `VERDICT.md` |
| C6 | 第一段完成即提交关闭 | commit+push+close | 本地==远端；Issue CLOSED | `COMMENT_final.md` |

## 3. 机制公式（冻结）

- `nm = Σ max(-c,0)/(Σ|c|+1e-30)`；`aniso = std(|c|)/mean(|c|)`。
- **非负曲率模长加权**：`w_loc = |c|/(Σ|c|+1e-30)`；`s_local = Σ_k w_loc,k·(1-(b_k/s_k)²)`。
- `d_full = sqrt(Σ b_k²+1e-12)`；`scale = (1-nm)·q50(d_full)+nm·q35(d_full)`；`s_abs = 1-(d_full/(scale+1e-12))²`；
  `s_global = 1-mean((b/s)²)`；`z = s_abs/(1+aniso) + 0.5·s_global + (0.5+0.5·tanh(2·nm))·s_local`。
- `u=(z-median(z))/max(IQR(z)/1.349,1e-6)`；`cap_pos=2.0+0.5·tanh(aniso)`；`cap_neg=2.0+1.5·nm`；
  `amp=cap_pos·tanh(max(u,0)/cap_pos)+cap_neg·tanh(min(u,0)/cap_neg)`；`K=exp(clip(gain·amp,-50,50))`。
- `Σ|c|=0` 或 `gain=0` 时显式 `K≡1`。

## 4. 数据契约

- 图：`assets/behavior_graph_2018/undirected.npz`（sha `21307d05…`）；item ids：`assets/behavior_graph_2018/item_ids.npy`。
- 曲率/块尺度：`results/research/issue572/motif_wedge_curvdiff_coords.npz`（sha `28750276…`）。
- `gain=(zero_log_distortion-adaptive_log_distortion)/zero_log_distortion`（issue572 stats，冻结标定）。
- `c` 只来自冻结校准，不由图拓扑推导。

## 5. 执行顺序

1. 复制源树（排除 `__pycache__`），核对 model 零 diff。
2. 写 `curvdiff_v28.py`、`zero_diag_v28.py`、`geokernel_v28_wedge.py`、`MECHANISM.md`、`scripts/build_target_v28.py`、`tests/test_geokernel_v28_wedge.py`；接线 `train_rqvae.py`。
3. 目标树全量 pytest；真实 4 卡 DDP smoke。
4. 生成 COPY_MANIFEST/MECHANISM_DIFF/TREE_SHA256SUMS/冻结输入；写 VERDICT/REPORT；提交推送关闭。
