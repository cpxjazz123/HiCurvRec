## 结论:#495 全链完成 —— 高覆盖 4-环模体优于内容基线,但显著弱于三角形模体与普通扩散坐标

单次正式运行,无重跑、无多种子、无消融(§19g)。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `TIGER_2018_graphm4_rq`;`A_□` 去弦 4-环模体、rank-32 谱坐标,替换原扩散坐标;`PROVENANCE.json` 完整 |
| 测试 | `38 passed`(含暴力参考实现);四卡 gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| 目标 | `motif_sq_coords.npz` `adda84ae…`;valid 9,755 / masked 167;398,562 无向模体对 |
| Stage2 | run `stage2_d949cf8561db459182a65a16aeeae25c`,四卡、global 4096、1000 epoch、seed 42,wall 49.5 s |
| SID | sha256 `ebdab66c…`;碰撞 `0.035981`;occupancy `249/256/256`;`l1_hard_er=13.9620` |
| 准入 | `allow=true`(仅 effective rank 8.06 诊断告警) |
| Stage3 | `Dec-02-2026_20-55-21`,150/150 epoch、四卡、beam 20;同次运行轨迹 |
| Stage4 | `PASS`、`archive_ready=true`、`issues=[]` |
| R2 | `r2:genrec/201/` 六件套已上传并校验 |

### 指标(同一 24,772 行)

| 对照 | 命中 | R@10 | 差 |
|---|---:|---:|---:|
| 本候选 | 2,306 | `0.09308897141934443` | — |
| `base_rq` | 2,093 | `0.08449055385112224` | **+213(+0.86 pp)** |
| `graphm3`(#488,R2 197) | 2,468 | `0.09962861295010496` | **−162(−0.65 pp)** |
| R2 163 `graphcoord` | 2,550 | `0.10293880187308252` | −244(−0.99 pp) |
| R2 123 `beh_rq` | 2,566 | `0.1035846923946391` | −260(−1.05 pp) |

L1/L2/L3/整 SID 首失 `11,932 / 8,461 / 1,288 / 785`;条件 `L2|L1=0.3410`、`L3|L2=0.7059`。
相对 #488:L1 首失更少(11,932 vs 12,271),但 L2 首失更多(8,461 vs 8,104)、L3 更多
(1,288 vs 1,161)、条件 `L3|L2` 更低(0.706 vs 0.736)——覆盖率提升没有转化为召回。

### 机制中间量

- `audit_loss=0.081601`、`audit_swap_delta=4.872e-05`;coverage `0.983169`。
- occupancy `249/256/256`;L3 碰撞 `0.035981`;refinement gain `0.8413` bits。

### 知识增量

- H22 / H26 **REFUTED**:覆盖不是瓶颈 —— 4-环模体覆盖 98.32%(三角 79.14%)却比三角模体少 162 命中。
- H23 **SUPPORTED**:4-环信号更嘈杂;L2 首失升 357 行、条件 `L3|L2` 降 0.030。
- H24 **SUPPORTED**(观察):与 R2 163 的差距集中在细层,而非 L1。
- H25 **INCONCLUSIVE**:普通扩散坐标仍领先所有单模体谱目标;该问题留待更大范围的机制搜索。

### 复核

`tools/iteration/replay.py`:13/13 PASS(SID 链 + 独立归约 R@5/R@10/NDCG + 5 个 artefact 哈希)。

交付:`results/research/issue495/VERDICT.md`、`stage3_analysis.json`、`HYPOTHESES.json`、`RUN_LOG.md`。
提交 `5524598eb1c376184e840b6b8d1c476241447e8b`。
