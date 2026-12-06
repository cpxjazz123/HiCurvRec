## 授权依据与锁定版本

第一段实施 Issue `#777`（`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`）已通过定时任务严格白盒审查，确认**零实现缺陷**：
- **锁定实施 Git SHA**：`d9ea39bb56`（证据收口 `9aeb451d7e`，`feat(issue777): port K_geo v9 analytic kernel to graphwedge`），本实跑 Issue **严禁修改核心核机制与 `model/*.py` 代码**；
- **已核验项**：
  - 彻底移除 257-knot 查表，采用全模体同构解析 `v9` 公式 `z = Σ(c_k/Σ|c|)(1-r_k²) + 0.5(1-mean r²)`、`K = exp(g·tanh(z))` 与稳定 SVD `zero_diag.py`（简并扰动 principal cosine `> 0.999999`）；
  - 冻结 `issue572` `graphwedge` 标定（`c = [-0.3187145, 0.6222178, 0.6609480, 0.6450862]`，`g = 0.40509366`）；规范 `target_identity.json` 键名（`path` / `sha256` / `content_digest` / `c/Σ|c|`）；
  - 冻结目标 `7468a2ea…`（`9,913` 有效节点，`kernel ∈ [0.6674494, 1.4158657]`，均值 `0.9838327`，增强 `42.5973%` / 衰减 `57.4027%`）；
  - `model/*.py` 零 diff、穿零连续性 `< 1e-5`、零曲率严格等价 `GW.build_arrays`、`47` 项单测与 4-rank DDP smoke 全绿（`DDP_OK world=4`）。

现正式签发**第二段：授权完整运行 Stage2/3/4 全链 Issue**。

## 第二段完整实跑验收标准（全部通过方可关闭）

1. **锁定代码版本核验**
   - 确认基于通过审计的 Git SHA `d9ea39bb56`（`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`）运行，核心核逻辑与 `model/*.py` 零改动；登记冻结目标 `7468a2ea…`。

2. **Stage2（4 卡 DDP, 1000 epochs, seed=42）**
   - 4 GPU 单机 DDP、`world_size=4`、`per-rank=1024`、累积 1、global batch 4096、1000 epochs、seed 42、KMeans `random_state=42`；四 rank 日志；
   - 登记 SID SHA-256、三层碰撞率、逐层占用、P/N/C、`l1_hard_er`（非 `null`）及核权重分布审计。

3. **SID 准入**
   - 跑既有准入闸门给出 `allow = true` 与全部精确数值（`collision_rate < 0.4` 等全绿），拒绝即停。

4. **Stage3（洁净 MCP 4 卡 DDP, `per-rank=1024`, `global=4096`, T5 150 epochs, beam=20）**
   - **必须通过规范 MCP 4-GPU `per-rank=1024`（`global=4096`）启动**，T5 同架构 150 epochs、seed 42、beam 20，同一次运行逐步 beam，禁止 replay；
   - 确保 `test_final.json` 含完整 `archive_binding` / `archive_binding_sha256` / `stage3_checkpoint_sha256`，并同轮产出 `predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`（`rank_mismatches = 0`）。

5. **Stage4**
   - `tools/stage4` 审定 `verdict=PASS`、`archive_ready=true`、`issues=[]`，完成 R2 归档。

6. **对照报告与下一步决策**
   - 基于同一 `24,772` 条测试行给出 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 `L2|L1` 与 `L3|L2`、`er`、逐层零命中占比，逐项对比：
     - `graphwedge` 冻结欧氏基线 `baseline_ref`: **`2,451`**（#501，`0.09894235427095108`）— **必须严格高于 `2,451`**
     - 历史 $K_{\mathrm{geo}}$ 对照：`v5 #751` **`2,541`** / `v1 #741` `2,478` / `#739` `2,459`
     - 阶段一 `graphwedge` 专家参考：`#604` `2,611`（`+6.53%`）、`#579` `2,610`（`+6.49%`）、`#647` `2,578`（`+5.18%`）
     - 历史参考：`base_rq` `2,093`（`8.4491%`）、`R2 163` `2,550`（`10.2939%`）、`R2 123` `2,566`（`10.3585%`）
   - 若通过（`> 2,451`），说明下一站 `graphm4`（`> 2,306`）进入 `v9` 同构统一第一段实施 Issue（禁训）的准备状态。

