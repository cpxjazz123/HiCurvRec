## 白盒审计结论（承接 #815）

已完成对 `#815`（`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/`，commit `7c4aff4745` / `c6efe6e8d4`）的白盒审计，确认**零实现缺陷**：
- **复制与目录规范**：由 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq/` 逐文件复制而来（14 个文件一致、仅修改 `graphcoord.py` 与 `train_rqvae.py`），`model/*.py` 4/4 与复制源逐字节一致（`PROVENANCE.json`：`source_matches_baseline=true`）；
- **无新增常数纯流形公式与四模体统一**：`geokernel_v18_recip.py` 保留 `v17` 的高斯消漏 `alpha = clip(rho * exp(-(rho - 1)^2), 0, 1)`（在 `graphrecip` 将残余楔形衰减降至 `7.65e-8`），并将 `effective_norm_weight` 恢复为常数 `0.5`（恢复 `0.5·s_global` 稳定项）；无 `.npz` 查表、无模体分支、无 `K_- * K_+`、无 `+1` 正交头。在冻结校准下：
  - `graphwedge` / `graphm3` / `graphm4` 分别保真 `v11` / `v13` / `v11`，Procrustes `0.04347 / 0.00814 / 0.04252`（全 `< 0.05`）；
  - `graphrecip`：`K ∈ [0.626079, 1.596720]`（`mean=1.070624`, `enhanced=47.79%`），与 `v9` 达到 Pearson `0.9999999999999998` / Spearman `0.9999999981` / Procrustes **`2.15e-8`**，同时相对 `v17` 实质迁移（Procrustes `0.81933`）、相对 `v16` 消除 7.5% 残余衰减（Procrustes `0.00748`）；
- **硬性数学约束**：`‖c‖=0` 或 `g=0` 严格退化为 `K ≡ 1` 且 `build_target` 走 `GR.build_arrays` 逐位等价分支；`c → 0` 与 `g → 0+` 连续收敛至 `K → 1`；`weighted_adjacency` 保持原始 CSR 存储顺序赋权；正定有界、零对角对称；
- **单测与冒烟**：`pytest` `59 passed`（`COMMENT_final.md` / `VERDICT.md`），4 卡 DDP gloo smoke 通过（`world_size=4, loss=38.02877102900297, finite/nonzero`），目标 `.npz` SHA `76d36667...`，公共 Infra 前后 SHA-256 完全一致，且 `#815` 阶段未执行任何 Stage2/3/4 训练。

## 本轮授权范围（第二段：完整实跑 Stage2/3/4，严禁改写核心机制）

- **锁定实施 Git SHA**：`c6efe6e8d4`（对应代码提交 `7c4aff4745`；`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/`、`geokernel_v18_recip.py`、`model/*.py`、冻结目标 `results/research/issue815/graphrecip_geokernel_v18_coords.npz` 严禁修改，禁止调参、多 seed 或消融）。

## 验收清单（C1–C6）

1. **C1 锁定与一致性校验**：确认运行树与 `c6efe6e8d4` / `7c4aff4745` 一致，`model/*.py` 与基线零 diff，冻结目标 SHA `76d36667...`（`target_identity.json`）一致；
2. **C2 Stage2 完整训练**：4 GPU 单机 DDP、`world_size=4`、`per-rank=1024`、累积 1、`global=4096`、1000 epochs、seed 42、KMeans `random_state=42`；记录四 rank 日志、SID SHA-256、L1/L2/L3 碰撞率、逐层占用、P/N/C、`l1_hard_er`（非 `null`）及核权重审计（`drift=0.0`）；
3. **C3 SID 准入闸门**：跑既有 `sid_quality` 准入闸门给出 `allow` 与精确数值，拒绝即停；
4. **C4 Stage3 洁净 4 卡实跑**：洁净 MCP 4 卡 DDP、`per-rank=1024`（`global=4096`）、T5 同架构 150 epochs、seed 42、beam 20，同一次运行逐步 trace（禁止 replay）；完整记录 `archive_binding` / `archive_binding_sha256` / `stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`，核验 `rank_mismatches=0`；
5. **C5 Stage4 与 R2 归档**：`tools/stage4` `verdict=PASS`、`archive_ready=true`、`issues=[]`，完成 R2 归档并更新账本；
6. **C6 完整对照报告**：同 24,772 行输出 `hits@10` / `Recall@10` / `NDCG@10`、与 `graphrecip` `baseline_ref`（`#719` 均值 `2,234.33`）、Stage-1 `#729`（`2,282`）、`v9 #772`（`2,266`）、`v17 #812`（`2,120`）、`v16 #809`（`2,234`）、`v15 #806`（`2,165`）、`v14 #803`（`2,191`）、`v13 #800`（`2,186`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）与 `R2 123`（`2,566`）的配对差与行级互换、L1/L2/L3/full-SID 首失及条件 `L2|L1` / `L3|L2`，并给出独立重算验证。

