## 授权依据与锁定版本

第一段有向扩展实施 Issue `#773`（`stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq`）已通过定时任务严格白盒审查，确认**零实现缺陷**：
- **锁定实施 Git SHA**：`c61390c0de`（`feat(issue773): directed graphffl K_geo implementation`），本实跑 Issue **严禁修改核心核机制与 `model/*.py` 代码**；
- **已核验项**：
  - 严格保留有向非对称结构：`A'_{uv} = w_{uv} * K(u, v)`，不做无向对称化（`(A' - A'^T).nnz = 135,118`），非对称扩散 `s = D_out^{-1/2} w`、`g = s + 0.5 s²` 与 rank-32 坐标构建；
  - 复用 `K_geo` 连续有符号核 `z = Σ(c_k/Σ|c|)(1-r_k²) + 0.5(1-mean r²)`、`K = exp(g·tanh(z))`；
  - 冻结目标 `e2db5b28…`（`6,883` 有效节点，`kernel ∈ [0.820345, 1.195005]`，均值 `0.965694`，增强 `41.0629%` / 衰减 `58.9370%`）；
  - `model/*.py` 零 diff、穿零连续性 `< 1e-5`、零曲率严格等价 `GF.build_arrays`、`43` 项单测与 4-rank DDP smoke 全绿（`DDP_OK world=4`）。

现正式签发**第二段：授权完整运行 Stage2/3/4 全链 Issue**。

## 第二段完整实跑验收标准（全部通过方可关闭）

1. **锁定代码版本核验**
   - 确认基于通过审计的 Git SHA `c61390c0de`（`stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_rq`）运行，核心核逻辑与 `model/*.py` 零改动；登记冻结目标 `e2db5b28…`。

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

6. **对照报告与五模体收口评估**
   - 基于同一 `24,772` 条测试行给出 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 `L2|L1` 与 `L3|L2`、`er`、逐层零命中占比，逐项对比：
     - `graphffl` 统一通过门槛 `baseline_ref(ffl)`: **`2,279.00`**（`#700` 三次复跑均值）— **必须严格高于 `2,279.00`**
     - 阶段一 `graphffl` 专家参考：`#683` `2,321`（`+1.84%`）
     - 历史参考：`base_rq` `2,093`（`8.4491%`）、`R2 163` `2,550`（`10.2939%`）、`R2 123` `2,566`（`10.3585%`）
   - 若通过（`> 2,279.00`），则在报告中给出**全部 5 个模体（`wedge`/`m4`/`m3`/`recip`/`ffl`）的统一核总览与下一步建议**。

