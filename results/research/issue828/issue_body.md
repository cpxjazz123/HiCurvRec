## 白盒审计结论（承接 #827）

已完成对 `#827`（`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/`，commit `d63db08036` / `94caa70ce9`）的白盒审计，确认**零实现缺陷**：
- **复制与目录规范**：由 `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm4_rq/` 逐文件复制而来（14 个文件一致、仅修改 `graphcoord.py` 与 `train_rqvae.py`、6 新增），`model/*.py` 4/4 与复制源逐字节一致（`PROVENANCE.json`：`source_matches_baseline=true`）；
- **零重拟合无查表统一公式**：`geokernel_v20_m4.py` 原封不动沿用 `#826` 的 `K_geo v20` 公式（`TRANSITION_LOW=0.265`, `TRANSITION_WIDTH=0.02`），绑定 `#553` `graphm4` 冻结标定；无 `.npz` 查表、无模体分支、无 `K_- * K_+`、无 `+1` 正交头；
- **硬性数学约束与目标健康度**：`‖c‖=0` 或 `g=0` 严格退化为 `K ≡ 1` 且 `build_target` 走 `GM4.build_arrays` 逐位等价分支；`c → 0` 与 `g → 0+` 连续收敛至 `1`；`weighted_adjacency` 保序赋权、零对角对称（`(out-out.T).nnz=0`）；目标 `graphm4_geokernel_v20_coords.npz`（`valid=9,754`, `786,506` 边）`K ∈ [0.890155, 1.110925]`（`mean=0.997690`, `enhanced=46.02%`），`effective rank = 24.389`（高于 `v11` 的 `24.091`），确为健康且实质不同于 `v11`（Procrustes `0.183102`）的新分支目标；
- **单测与冒烟**：`pytest` `57 passed`（`COMMENT_final.md`），4 卡 DDP gloo smoke 通过（`loss=34.11130952963604`），目标 `.npz` SHA `7fbf2a33...`，公共 Infra 前后 SHA-256 完全一致，且 `#827` 阶段未执行任何 Stage2/3/4 训练。

## 本轮授权范围（第二段：完整实跑 Stage2/3/4，严禁改写核心机制）

- **锁定实施 Git SHA**：`94caa70ce9`（对应代码提交 `d63db08036`；`stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/`、`geokernel_v20_m4.py`、`model/*.py`、冻结目标 `results/research/issue827/graphm4_geokernel_v20_coords.npz` 严禁修改，禁止调参、多 seed 或消融）。

## 验收清单（C1–C6）

1. **C1 锁定与一致性校验**：确认运行树与 `94caa70ce9` / `d63db08036` 一致，`model/*.py` 与基线零 diff，冻结目标 SHA `7fbf2a33...`（`target_identity.json`）一致；
2. **C2 Stage2 完整训练**：4 GPU 单机 DDP、`world_size=4`、`per-rank=1024`、累积 1、`global=4096`、1000 epochs、seed 42、KMeans `random_state=42`；记录四 rank 日志、SID SHA-256、L1/L2/L3 碰撞率、逐层占用、P/N/C、`l1_hard_er`（非 `null`）及核权重审计（`drift=0.0`）；
3. **C3 SID 准入闸门**：跑既有 `sid_quality` 准入闸门给出 `allow` 与精确数值，拒绝即停；
4. **C4 Stage3 洁净 4 卡实跑**：洁净 MCP 4 卡 DDP、`per-rank=1024`（`global=4096`）、T5 同架构 150 epochs、seed 42、beam 20，同一次运行逐步 trace（禁止 replay）；完整记录 `archive_binding` / `archive_binding_sha256` / `stage3_checkpoint_sha256`、`predictions/`、`decode_trace.npz`、`decode_trace_manifest.json`、`decode_trace_table.csv`、`meta.json`，核验 `rank_mismatches=0`；
5. **C5 Stage4 与 R2 归档**：`tools/stage4` `verdict=PASS`、`archive_ready=true`、`issues=[]`，完成 R2 归档并更新账本；
6. **C6 完整对照报告**：同 24,772 行输出 `hits@10` / `Recall@10` / `NDCG@10`、作为独立机制对照 `graphm4` `baseline_ref`（`#495` `2,306`）、Stage-1 `#663`（`2,404`）、`v5 #754`（`2,368`）、`v11 #788`（`2,340`）、`#553 curvdiff`（`2,313`）、`base_rq`（`2,093`）、`R2 163`（`2,550`）与 `R2 123`（`2,566`）的配对差与行级互换、L1/L2/L3/full-SID 首失及条件 `L2|L1` / `L3|L2`，并给出独立重算验证（若 `v20(m4)` 通过 `2,306`，则 `v20` 达成五模体全部实跑兼容）。

