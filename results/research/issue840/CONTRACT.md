# Issue #840 CONTRACT — graphm3 K_geo v23 全链实跑

- issue body sha256: `a6ddfe688e932922249673a6cc405cb60d99e7ebe35c2c81d26571dfd71e6bd5`
- 锁定 SHA `a628e57d0d`;当前 HEAD 与锁定 SHA 在候选树零 diff。
- INFRA_MODE **FROZEN**;不改机制代码;禁止多 seed/消融/重跑。
- 修改范围:仅 `results/research/issue840/` 证据。

## 验收清单(C1–C10)

| # | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | Stage2 4-card DDP: world 4, per-rank 1024, accum 1, global 4096, 1000 epochs, seed 42 | 全部满足 | v23 树 | stage2_start |
| C2 | 四 rank 日志、SID SHA、L1/L2/L3 碰撞、occupancy、P/N/C、l1_hard_er、kernel drift | 全部登记 | Stage2 result | 本目录 metrics |
| C3 | C3 gate allow=true | ==true | SID | sid_quality |
| C4 | Stage3: per-rank 1024, 150 epochs, seed 42, beam 20, in-test trace | 全部满足 | Stage3 result | stage3_start |
| C5 | 归档字段完整 | 全部存在 | Stage3 result | Stage4 |
| C6 | Stage4 PASS, archive_ready=true, issues=[] | 全部满足 | audit | MCP |
| C7 | R2 六件套, 目录与文件数 | 登记 | R2 | upload_stage3 |
| C8 | hits/Recall@10/NDCG@10 同 24,772 行 | 有数值 | test_final | analysis |
| C9 | 对照 2301.33/2344/2254/2377/2366/2093/2550/2566 的配对差与 win/loss | 有数值 | 冻结结果 | analysis |
| C10 | 首失分布、L2\|L1、L3\|L2、er、零命中、独立 replay | 有数值 | Stage3 | analysis/replay |
