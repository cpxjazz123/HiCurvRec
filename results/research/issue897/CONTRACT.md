# Issue #897 CONTRACT — K_geo v27 中位数中性去截断统一核（graphwedge，第一段：机制实施，禁训）

## 0. 冻结身份

| 项 | 值 |
|---|---|
| Issue | #897 |
| 标题 | 【图结构监督迭代】第一段：机制实施（严禁启动 Stage2/3 训练）— K_geo v27 中位数中性去截断统一核（graphwedge 先行，TIGER_2018_graphwedge_geokernel_v27_rq） |
| 正文 sha256 | `71011b84aed5377a0cb737626aafbeeafa363d7ab59eeef0ba88eac0814da4ca` |
| `issue_body.md` | `results/research/issue897/issue_body.md`（3261 bytes） |
| 复制起点 | `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`（唯一允许起点） |
| 目标树 | `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v27_rq` |
| 冻结时间 | 2026-12-08（本地 +11） |

## 1. 流程约束与训练判定

- **第一阶段，严禁训练**：不启动 Stage2、SID 导出/准入、Stage3、Stage4；不调用 `stage2_start`/`stage3_start`/`launcher.launch`。
- **`model/*.py` 零改动**：与复制起点逐字节一致。
- **硬禁止**：`beh` 监督、普通全图共现扩散坐标、由图曲率（Forman/Ollivier-Ricci/度数/三角闭合/Jaccard）推导或初始化 `c`、模体分支、写死固定曲率、`K_- * K_+` 双核重写。
- `INFRA_MODE = FROZEN`：不改 `tools/`、不改启动/准入框架；新增仅目标树与 `results/research/issue897/`。
- 机制修改范围：目标树的 graphcoord 机制支持模块、trainer 接线、机制测试；不触碰 `model/`。

## 2. 验收清单

| 编号 | 原文要求 | 判据 | 阈值 | 数据 | 输出 |
|---|---|---|---|---|---|
| C1 | "登记基线 Git SHA、复制清单与逐文件 SHA-256、机制 diff、冻结输入 SHA；核验 `model/*.py` 零 diff" | `COPY_MANIFEST.json`：源/目标逐文件 sha256/bytes；`MECHANISM_DIFF.diff`；`model/*.py` 源==目标；冻结输入 sha | 16 个源文件全部登记；model 4/4 零 diff；冻结输入 sha 与模块常量一致 | 源树；`assets/behavior_graph_2018/*`；`results/research/issue572/*` | `results/research/issue897/` |
| C2 | 机制公式、纯流形 `c` 参数化、零曲率严格退化与正定有界性 | `MECHANISM.md` + 代码；`sum|c|=0` 或 `gain=0` 时 `K≡1`（<1e-12）；`K∈(0, exp(50)]` 且有限 | 公式逐项一致；无模体分支/查表/固定曲率 | 冻结校准 `c`、`sigmas`、`blocks` | `geokernel_v27_wedge.py`、`MECHANISM.md` |
| C3 | 全部机制单测 | pytest（目标树 tests） | 0 failed / 0 skipped；含：零曲率与欧氏 `build_arrays` 逐位相等、全正/混合符号兼容、去自环与 `(A-A^T).nnz==0`、同度拓扑对照、`curvdiff` gradcheck 非零、零权重等价 | 合成图 + 冻结输入 | `PYTEST_KERNEL.log` |
| C4 | "真实 `world_size=4` DDP smoke 测试" | 4 进程 gloo DDP 前反向 + all-reduce step | 4 进程全部 exit 0，输出 `DDP_OK world=4` | 目标树 model/graphcoord | `DDP_SMOKE.log` |
| C5 | 无训练/越界 | 检查目标树无 Stage2/3 启动调用；无 beh/共现坐标 | 无启动、无 beh、无全图共现 | 目标树源码 | `VERDICT.md` |
| C6 | 第一段完成即提交关闭 | commit + push + close #897 | 本地==远端；Issue CLOSED | 仓库 | `COMMENT_final.md` |

## 3. 机制公式（冻结，实现不得偏离）

- `nm = Σ max(-c,0) / (Σ|c| + 1e-30)`；`aniso = std(|c|)/mean(|c|)`；`blend = tanh(2·nm)`。
- `d_full = sqrt(Σ_k b_k² + 1e-12)`；`scale = (1-nm)·q50(d_full) + nm·q35(d_full)`；
  `s_abs = 1 - (d_full/(scale+1e-12))²`；`s_global = 1 - mean_k((b_k/s_k)²)`；
  `w_loc = (1-blend)·c/Σ|c| + blend·|c|/Σ|c|`；`s_local = Σ_k w_loc,k·(1-(b_k/s_k)²)`；
  `z = (1/(1+aniso))·s_abs + 0.5·s_global + (0.5+0.5·blend)·s_local`。
- `u = (z - median(z)) / max(IQR(z)/1.349, 1e-6)`；`cap_pos = 1.5 + 0.5·tanh(aniso)`；`cap_neg = 2.0 + 1.5·nm`；
  `amp = cap_pos·tanh(max(u,0)/cap_pos) + cap_neg·tanh(min(u,0)/cap_neg)`；`K = exp(clip(gain·amp, -50, 50))`。
- `Σ|c| = 0` 或 `gain = 0` 时显式 `K ≡ 1`。

## 4. 数据契约

- 图：`assets/behavior_graph_2018/undirected.npz`（sha `21307d05…`），item ids：`assets/behavior_graph_2018/item_ids.npy`。
- 曲率/块尺度：`results/research/issue572/motif_wedge_curvdiff_coords.npz`（sha `28750276…`，`c` 4 块、`block_scales` 4 块）。
- `gain = (zero_log_distortion - adaptive_log_distortion)/zero_log_distortion`（issue572 stats；冻结标定，非试值）。
- `c` 只来自上述冻结校准，不由图拓扑推导；目标块距离使用校准的块几何与 `block_scales`。

## 5. 执行顺序

1. 复制源树（排除 `__pycache__`），核对 model 零 diff。
2. 写 `curvdiff_v27.py`（块测地距离，支持 autograd）、`zero_diag_v27.py`、`geokernel_v27_wedge.py`、`tests/test_geokernel_v27_wedge.py`；修改 `train_rqvae.py` 接线。
3. 目标树全量 pytest（先红后绿）；真实 4 卡 DDP smoke。
4. 生成 COPY_MANIFEST/MECHANISM_DIFF/MECHANISM.md/冻结输入清单；写 VERDICT/REPORT；提交推送并关闭。
