## 任务定位（两段式工作流 — 第二段：授权完整运行 Stage2/3/4 全链）

上一轮第一段实施 Issue #834 已关闭，经定时任务白盒审查确认 **零实现缺陷**：
- 候选目录：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/`（源自 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/`）
- `model/__init__.py`、`model/layers.py`、`model/model.py`、`model/utils.py` 4/4 与源树 SHA-256 逐字节一致
- 根因定位准确：`v21`（`2,466`）相对 `v11`（`2,569`）倒退 `103` hits 的唯一公式差异为 `s_local` 块权重符号导致负曲率块 `c_0=-0.31871` 贡献反转（`+0.141842 → -0.141842`），引发 L1 首失 `+243`；
- `K_geo v22` 采用连续纯流形混合 `w_k = (1-alpha)*c_k/sum|c| + alpha*|c_k|/sum|c|`：
  - 在 `graphwedge`（`alpha=1.0`）上与 `v11` Procrustes 残差仅 `2.24e-10`；
  - 在 `graphm4`/`graphm3`/`graphffl`（`alpha=0.0`）上逐位复现 `v20` 公式；
  - 在 `graphrecip`（`alpha=7.649e-8`）上 kernel 最大差仅 `2.04e-8`；
- 已直接绑定 `GW.ITEMS_SHA256` 与 `GW.METADATA_SHA256`，目标 `results/research/issue834/graphwedge_geokernel_v22_coords.npz`（sha `59a717cc…`，`valid=9913`）与 `target_identity.json` 自洽；`56 passed`、4-rank gloo DDP smoke PASS、红证（强制 signed）被捕获。

---

## 1. 锁定代码版本与硬性约束
- **锁定实施 Git SHA**：`5ba9ae1218`
- **严禁修改核心机制代码**（`geokernel_v22_wedge.py`、`curvdiff_mixed.py`、`graphcoord.py`、`zero_diag.py`、`model/*.py` 等不得改写逻辑）。
- `model/*.py` 保持与基线 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/model/*.py` 逐字节一致。
- 禁用 `beh` 监督；不跑重复运行、多 seed、置换/消融/重训参照；不讨论 run-to-run 噪声。

---

## 2. 第二段标准验收清单（必须全链完整执行）

1. **Stage2（4 卡单机 DDP）**
   - 配置：`world_size=4`、`per-rank=1024`、梯度累积 `1`、global batch `4096`、`1000 epochs`、`seed=42`、KMeans `random_state=42`；
   - 核验并登记：四 rank 完整日志、导出 SID 文件 SHA-256、L1/L2/L3 三层碰撞率、逐层码本占用、P/N/C、`l1_hard_er`（非 `null`）、目标核权重分布及零漂移审计。
2. **SID 准入闸门**
   - 运行既有准入闸门（C3 gate），记录 `allow` 布尔值与全部指标数值；若 `allow=false` 立即停止并报告。
3. **Stage3（洁净 MCP 4 卡 DDP）**
   - 配置：`per-rank=1024`（`global=4096`）、T5 同架构 `150 epochs`、`seed=42`、`beam=20`；同一次运行内完成评估与逐步 beam trace（禁止单独 replay 替代训练同轮 trace）；
   - 完整归档：`archive_binding`、`stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`、`test_final.json`。
4. **Stage4 审计与 R2 归档**
   - 运行 `tools/stage4` 审计并确认 `verdict=PASS`、`archive_ready=true`、`issues=[]`；
   - 完成 R2 归档并登记 R2 目录与文件数。
5. **完整对照报告（同 24,772 行）**
   - 报告 `hits@10`、`Recall@10`、`NDCG@10`；
   - 配对差与行级互换（win/loss）：对照冻结欧氏基线 `baseline_ref(graphwedge) = 2,451`（`#501`）、`K_geo v11 #786`（`2,569`）、`K_geo v21 #832`（`2,466`）、Stage-1 最优 `#604`（`2,611`）/`#579`（`2,610`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）与 `R2 123`（`2,566`）；
   - L1/L2/L3/full-SID 首失分布、条件命中率 `L2|L1` 与 `L3|L2`、有效秩 `er`、逐层零命中占比与独立 replay 核验。

