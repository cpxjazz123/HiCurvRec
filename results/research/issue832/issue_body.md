## 任务定位（两段式工作流 — 第二段：授权完整运行 Stage2/3/4 全链）

上一轮第一段实施 Issue #830 已关闭，经定时任务白盒审查确认 **零实现缺陷**：
- 候选目录：`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v21_rq/`（源自 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq/`）
- `model/__init__.py`、`model/layers.py`、`model/model.py`、`model/utils.py` 4/4 与源树 SHA-256 逐字节一致
- 严格满足零曲率退化（`K ≡ 1`）、纯流形曲率驱动、正定有界对称去自环、无模体分支/查表/`K_- * K_+` 双核重写
- 目标文件 `results/research/issue830/graphwedge_geokernel_v21_coords.npz`（sha `6ec370fd…`，valid 9913）与 `target_identity.json` 自洽；`54 passed`、4-rank gloo DDP smoke PASS、红证变异被测试捕获
- 尽管 #830 诊断表明 `v21` 是 `v20` 统一公式在楔形校准上的合法前沿（Procrustes vs `v11` = `0.04347`），但 `v20/v21` 统一公式尚未在 `graphwedge` 上完成 Stage2/3/4 实跑（此前仅跑过 `v11 #786 = 2,569`，而 `v20` 已在 `graphm4 #828` 上较 `v11` 提升 `+32` hits），因此授权本次完整实跑以获取 `v20/v21` 在 `graphwedge` 上的实测闭环证据。

---

## 1. 锁定代码版本与硬性约束
- **锁定实施 Git SHA**：`bc4b9b9177`
- **严禁修改核心机制代码**（`geokernel_v21_wedge.py`、`curvdiff_mixed.py`、`graphcoord.py`、`zero_diag.py`、`model/*.py` 等不得改写逻辑）。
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
   - 配对差与行级互换（win/loss）：对照冻结欧氏基线 `baseline_ref(graphwedge) = 2,451`（`#501`）、`K_geo v11 #786`（`2,569`）、Stage-1 最优 `#604`（`2,611`）/`#579`（`2,610`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）与 `R2 123`（`2,566`）；
   - L1/L2/L3/full-SID 首失分布、条件命中率 `L2|L1` 与 `L3|L2`、有效秩 `er`、逐层零命中占比与独立 replay 核验。

