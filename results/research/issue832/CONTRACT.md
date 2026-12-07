# Issue #832 CONTRACT — K_geo v21 graphwedge 全链实跑

- issue body sha256: `815a4b7de7771a18c274b494f52b135a3d5b56284b0807a723483bdbb6f1230b`
- 锁定实施 SHA: `bc4b9b9177`;当前 HEAD `4c4a59f35d` 与锁定 SHA 在候选树 `git diff --stat` 为空(仅 PROGRESS 文档差异)。
- INFRA_MODE: **FROZEN**——issue 只授权实跑,禁止改写机制代码(`geokernel_v21_wedge.py`、`curvdiff_mixed.py`、`graphcoord.py`、`zero_diag.py`、`model/*.py`);未改 `tools/`、`stage3_T5Train/`、`assets/`。
- 修改范围:仅 `results/research/issue832/` 证据与轮次文档;Stage2/3 产物落在规范结果目录。

## 验收清单(C1–C10)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | Stage2 4-card DDP: world=4, per-rank=1024, global 4096, 1000 epochs, seed=42 | 全部满足 | v21 树 | `stage2_start`/日志 |
| C2 | 四 rank 完整日志、SID SHA、L1/L2/L3 碰撞、逐层占用、P/N/C、l1_hard_er 非 null | 全部登记 | Stage2 result | 产物/分析脚本 |
| C3 | SID 准入闸门 allow=true | `== true` | `sid_quality` | `stage3_start` 强制 |
| C4 | Stage3: per-rank=1024, 150 epochs, seed=42, beam=20, in-test trace | 全部满足 | Stage3 result | `stage3_start`/`test_final.json` |
| C5 | 归档字段: archive_binding, stage3_checkpoint_sha256, predictions, decode_trace.npz/manifest/table, meta, test_final | 全部存在 | Stage3 result | Stage4/审计 |
| C6 | Stage4: verdict=PASS, archive_ready=true, issues=[] | 全部满足 | Stage4 audit | MCP |
| C7 | R2 归档: 目录与文件数登记 | 六件套 | R2 | upload_stage3.py |
| C8 | hits@10 / Recall@10 / NDCG@10 同 24,772 行 | 有数值 | Stage3 test_final | analysis/replay |
| C9 | 对照: 2451/2569/2611/2610/2093/2550/2566 的配对差与 win/loss | 有数值 | 冻结结果 | analysis |
| C10 | L1/L2/L3/full 首失、L2\|L1、L3\|L2、er、逐层零命中、独立 replay | 有数值 | Stage3 | analysis/replay |
