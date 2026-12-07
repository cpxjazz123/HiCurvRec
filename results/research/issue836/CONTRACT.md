# Issue #836 CONTRACT — K_geo v22 graphwedge 全链实跑

- issue body sha256: `d19dce22c05f1a25af7f5495e9f7d74dd2866aba30fb60037b1b51e4802adae8`
- 锁定 SHA `5ba9ae1218`;当前 HEAD 与锁定 SHA 在 v22 树的 `git diff --stat` 为空。
- INFRA_MODE **FROZEN**;不改机制代码;禁止多 seed/消融/重跑。
- 修改范围:仅 `results/research/issue836/` 证据;Stage2/3 产物在规范结果目录。

## 验收清单(C1–C10)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | Stage2 4-card DDP: world 4, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42 | 全部满足 | v22 树 | stage2_start/日志 |
| C2 | 四 rank 日志、SID SHA、L1/L2/L3 碰撞、occupancy、P/N/C、l1_hard_er、kernel drift | 全部登记 | Stage2 result | 本目录 metrics 脚本 |
| C3 | C3 gate allow=true | ==true | SID | sid_quality |
| C4 | Stage3: per-rank 1024, 150 epochs, seed 42, beam 20, in-test trace | 全部满足 | Stage3 result | stage3_start |
| C5 | archive_binding, checkpoint sha, predictions, decode_trace.npz/manifest/table, meta, test_final | 全部存在 | Stage3 result | Stage4 |
| C6 | Stage4 PASS, archive_ready=true, issues=[] | 全部满足 | audit | MCP |
| C7 | R2 六件套, 目录与文件数 | 登记 | R2 | upload_stage3 |
| C8 | hits/Recall@10/NDCG@10 同 24,772 行 | 有数值 | test_final | analysis |
| C9 | 对照 2451/2569/2466/2611/2610/2093/2550/2566 的配对差与 win/loss | 有数值 | 冻结结果 | analysis |
| C10 | 首失分布、L2\|L1、L3\|L2、er、零命中、独立 replay | 有数值 | Stage3 | analysis/replay |
