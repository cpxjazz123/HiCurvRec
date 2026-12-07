## 任务定位（两段式工作流 — 第二段：授权完整运行 Stage2/3/4 全链）

上一轮第一段实施 Issue #839 已关闭，经定时任务白盒审查确认 **零实现缺陷**：
- 候选目录：`stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v23_rq/`（源自 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq/`）
- `model/__init__.py`、`model/layers.py`、`model/model.py`、`model/utils.py` 4/4 与源树 SHA-256 逐字节一致
- 根因定位精确：`v22`（`2,254`）与 `v13`（`2,344`）在 `graphm3` 上退步集中在 L3/full 首失（`+198/+114`），唯一公式差异为 balanced 分支的中心化（`v13` 无中心化 vs `v22` `z - q50(z)`）；
- `K_geo v23` 采用纯流形门控 `z_bal = z - alpha * q50(z)`（相对 `v22` 仅 1 行改动）：
  - `graphm3`（`alpha=0`）：逐位恢复为 `v13` 冻结目标（sha `d9ae3212…`，Procrustes `2.2e-15`，effrank `31.342617`）；
  - `graphwedge`（`alpha=1`）：精确保持 `v22` 分支；
  - `graphm4`/`graphrecip`/`graphffl`（`w=1` 或 `gate=1` 走 `tanh(z)`）：中心化无关（`kernel_max_abs_delta = 0.0`）；
- 满足零曲率退化（`K≡1`）、纯流形曲率驱动、正定有界对称去自环、无模体分支/查表/`K_- * K_+` 双核重写；`56 passed`、4-rank gloo DDP smoke PASS、红证（强制楔形 regime）被捕获。

---

## 1. 锁定代码版本与硬性约束
- **锁定实施 Git SHA**：`a628e57d0d`
- **严禁修改核心机制代码**（`geokernel_v23_m3.py`、`curvdiff_m3.py`、`graphcoord.py`、`zero_diag.py`、`model/*.py` 等不得改写逻辑）。
- `model/*.py` 保持与基线 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq/model/*.py` 逐字节一致。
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
   - 配对差与行级互换（win/loss）：对照冻结欧氏基线 `baseline_ref(graphm3) = 2,301.33`（`#653`）、`K_geo v13 #797`（`2,344`）、`K_geo v22 #838`（`2,254`）、`v7 #763`（`2,377`）、Stage-1 `#579`（`2,366`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）与 `R2 123`（`2,566`）；
   - L1/L2/L3/full-SID 首失分布、条件命中率 `L2|L1` 与 `L3|L2`、有效秩 `er`、逐层零命中占比与独立 replay 核验。

