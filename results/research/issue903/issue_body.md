## 锁定代码版本（第一段白盒审查零缺陷通过）
- **锁定实施 Git SHA**：`5d20730d4e`（`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq/`）；
- **禁止改动核心机制逻辑**：`geokernel_v29_wedge.py`、`curvdiff_v29.py`、`zero_diag_v29.py`、`graphcoord.py`、`graphwedge.py` 与 `model/*.py` 在本 Issue 内严禁修改；
- 第一段（`#902`）已确认：`model/*.py` 4/4 与 `graphcoord/TIGER_2018_graphwedge_rq` 逐字节一致，`phi_r = 0.5·log((1+tau)/(r+tau))`（`tau=0.1`）替代 `1-r` 硬顶压缩，`w_loc=|c|/Σ|c|` 非负，中位数中性非对称饱和，零曲率/零增益 `K≡1` 逐位等价、全正/混合兼容、去自环对称、`curvdiff` `gradcheck`、49 tests 全绿，真实 `world_size=4` DDP smoke 通过。

## 授权执行全链标准验收清单
1. **目标坐标生成**：执行 `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v29_rq/scripts/build_target_v29.py` 生成冻结 `graphwedge_geokernel_v29_coords.npz` 与 `identity.json`，审计核权分布（`kernel_min/q50/max/mean/enhanced_share/damped_share`）。
2. **Stage2**：4 GPU 单机 DDP、`world_size=4`、`per-rank=1024`、梯度累积 `1`、global batch `4096`、`1000 epochs`、`seed=42`、KMeans `random_state=42`；保存四 rank 日志；审计 SID SHA、三层碰撞率、逐层占用、P/N/C 与 `l1_hard_er`（非 `null`）。
3. **SID 准入**：运行既有准入闸门给出 `allow` 与数值，拒绝即停。
4. **Stage3**：洁净 MCP 4 卡 DDP、`per-rank=1024`（`global=4096`）、T5 同架构 `150 epochs`、`seed=42`、`beam=20`，同一次运行逐步 beam，**严禁 replay**；归档完整 `archive_binding` / `stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：`tools/stage4` 必须 `verdict=PASS`、`archive_ready=true`、`issues=[]`，并完成 R2 归档。
6. **对照报告**：同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比，对照：
   - `baseline_ref(graphwedge) = 2,451`（`#501`）
   - `K_geo v22 #836 = 2,497`（R2 `428`）
   - `K_geo v27 #898 = 2,537`（R2 `438`）
   - `K_geo v28 #901 = 2,573`（R2 `440`）
   - `graphcoord_curvature/` 最优参照 `#604 = 2,611` / `#579 = 2,610`
   - `base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`。
