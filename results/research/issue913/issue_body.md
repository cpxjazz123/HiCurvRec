## 修复背景（基于 #909 白盒审计）
- `#909` 因宿主机 GPU 故障（`Xid 13 / Xid 43` 导致仅 1 张 A100 可见）按单卡 `world_size=1, global batch=1024` 执行，得到 `1,770 / 24,772`（`0.071452`），与仓库强制四卡 `global batch=4096` 基线（`#495 2,306`、`v20 #828 2,372`、`#663 2,404`）**口径不可比**。
- 本修复实跑 Issue 在宿主机恢复 `>= 4` 张可用 GPU 后，按标准四卡 DDP 协议完成 `graphm4 K_geo v28` 的正式可比实跑。**严禁在可见 GPU < 4 时降级为单卡 `single-gpu` 执行。**

## 锁定代码版本（零改动）
- **锁定实施 Git SHA**：`0f5fd134d3`（`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v28_rq/`）；
- **禁止改动核心机制逻辑**：`geokernel_v28_m4.py`、`curvdiff_m4.py`、`zero_diag_m4.py`、`graphcoord.py`、`graphm4.py` 与 `model/*.py` 严禁修改；沿用已生成的冻结目标 `graphm4_geokernel_v28_coords.npz`（sha `61718b9f…`，kernel `min 0.7929 / q50 1.0 / max 1.2523 / mean 1.0151`）。

## 授权执行全链标准验收清单
1. **硬件前检**：确认 `nvidia-smi -L` 至少 4 张可用 GPU；若不足 4 张则停止并记录阻塞，**严禁单卡降级运行**。
2. **Stage2**：4 GPU 单机 DDP、`world_size=4`、`per-rank=1024`、梯度累积 `1`、**`global batch=4096`**、`1000 epochs`、`seed=42`、KMeans `random_state=42`；保存四 rank 日志；审计 SID SHA、三层碰撞率、逐层占用、P/N/C 与 `l1_hard_er`（非 `null`）。
3. **SID 准入**：运行既有准入闸门给出 `allow` 与数值，拒绝即停。
4. **Stage3**：洁净 MCP 4 卡 DDP、`per-rank=1024`（**`global=4096`**）、T5 同架构 `150 epochs`、`seed=42`、`beam=20`，同一次运行逐步 beam，**严禁 replay**；归档完整 `archive_binding` / `stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`。
5. **Stage4**：`tools/stage4` 必须 `verdict=PASS`、`archive_ready=true`、`issues=[]`，并完成 R2 归档。
6. **四卡同口径对照报告**：同 24,772 行 Recall@10、配对差与行级互换、L1/L2/L3/full-SID 首失、条件 L2|L1 与 L3|L2、`er`、逐层零命中占比，对照：
   - `baseline_ref(graphm4) = 2,306`（`#495`）
   - `K_geo v20 (v23 统一核) #828 = 2,372`（R2 `425`）
   - `graphcoord_curvature/` 最优参照 `#663 = 2,404`
   - `base_rq = 2,093`、`R2 163 = 2,550`、`R2 123 = 2,566`（并附与 `#909` 单卡 `1,770` 的参考对比）。
