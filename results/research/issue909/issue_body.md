## 锁定代码版本（第一段白盒审查零缺陷通过）
- **锁定实施 Git SHA**：`0f5fd134d3`（`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq/`）；
- **禁止改动核心机制逻辑**：`geokernel_v28_m4.py`、`curvdiff_m4.py`、`zero_diag_m4.py`、`graphcoord.py`、`graphm4.py` 与 `model/*.py` 在本 Issue 内严禁修改；
- 第一段（`#906`）已确认：`model/*.py` 4/4 与 `graphcoord/TIGER_2018_graphm4_rq` 逐字节一致，`score/caps/amplitude/kernel_value` 与 `graphwedge v28`（`7e5d0decac`）逐位一致，仅绑定 `graphm4` 自身冻结校准（`issue553`，`b04467a7…`，`gain=0.1163752…`），目标核权 `min=0.7929 / q50=1.0 / max=1.2523 / mean=1.0151`，52 tests 全绿，真实 `world_size=4` DDP smoke 通过。

## 授权执行全链标准验收清单
1. **目标坐标核对**：使用已构建或复核冻结 `graphm4_geokernel_v28_coords.npz`（sha `61718b9f…`）与 `target_identity.json`。
2. **Stage2**：4 GPU 单机 DDP、`world_size=4`、`per-rank=1024`、梯度累积 `1`、global batch `4096`、`1000 epochs`、`seed=42`、KMeans `random_state=42`；保存四 rank 日志；审计 SID SHA、三层碰撞率、逐层占用、P/N/C 与 `l1_hard_er`（非 `null`）。
3. **SID 准入**：运行既有准入闸门给出 `allow` 与数值，拒绝即停。
4. **Stage3**：洁净 MCP 4 卡 DDP、`per-rank=1024`（`global=4096`）、T5 同架构 `150 epochs`、`seed=42`、`beam=20`，同一次运行逐步 beam，**严禁 replay**；归档完整 `archive_binding` / `stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：`tools/stage4` 必须 `verdict=PASS`、`archive_ready=true`、`issues=[]`，并完成 R2 归档。
6. **对照报告**：同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比，对照：
   - `baseline_ref(graphm4) = 2,306`（`#495`）
   - `K_geo v20 (v23 统一核) #828 = 2,372`（R2 `425`）
   - `graphcoord_curvature/` 最优参照 `#663 = 2,404`
   - `base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`。
