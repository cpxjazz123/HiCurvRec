## 结论:#489 全链完成 —— 双模体分层坐标优于内容基线,但未超过普通扩散坐标

单次正式运行,无重跑、无多种子、无消融(§19g)。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `TIGER_2018_graphhier_rq`;新增 `graphhier.py`、双读出头与 level-STE 输出;`PROVENANCE.json` 完整 |
| 测试 | `40 passed`;四卡 gloo smoke `DDP_OK world=4 loss=1.62917697 l1=0.00143892 l2=0.00525994` |
| Stage2 | run `stage2_e761ca0070414f8bab7f0418b5a53137`,四卡、global 4096、1000 epoch、seed 42,wall 51.0 s |
| 目标 | `hier_motif_coords.npz` `391ba9bf…`;三角覆盖 7,852(0.7914),去弦 4-环覆盖 9,755(0.9832),199,281 模体对 |
| SID | sha256 `08c37610…`;碰撞 `0.034368`;occupancy `253/256/256`(最大桶 141/218/102);`l1_hard_er=15.5719` |
| 准入 | `allow=true`(collision 0.0344,quant 0.0851,rank 6.52) |
| Stage3 | `Dec-02-2026_19-50-12`,150/150 epoch、四卡、beam 20;同次运行轨迹 |
| Stage4 | `PASS`、`archive_ready=true`、`issues=[]` |
| R2 | `r2:genrec/198/` 六件套已上传并校验 |

### 指标(同一 24,772 行)

| 对照 | 命中 | R@10 | 差 |
|---|---:|---:|---:|
| 本候选 | 2,384 | `0.09623768771193282` | — |
| `base_rq` | 2,093 | `0.08449055385112224` | **+291(+1.17 pp)** |
| R2 163 `graphcoord` | 2,550 | `0.10293880187308252` | −166(−0.67 pp) |
| R2 123 `beh_rq` | 2,566 | `0.1035846923946391` | −182(−0.73 pp) |

L1/L2/L3/整 SID 首失 `11,556 / 8,520 / 1,533 / 779`;条件 `L2|L1=0.3553`、`L3|L2=0.6736`。
相对 R2 163:L1 首失减少 762 行(11,556 vs 12,318),但 L3 首失增加 495 行(1,533 vs 1,038),
条件 `L3|L2` 由 0.761 跌到 0.674 —— 增益被细层损失抵消。

### 机制中间量

- `audit_loss_l1=0.039565`、`audit_loss_l2=0.066904`;`audit_swap_delta_l1=6.574e-05`、`_l2=5.130e-05`。
- occupancy `253/256/256`,无 #485 式 L1 坍缩。
- L3 碰撞 `0.034368`,优于基线的 `0.036686`;但 refinement gain 只有 `0.8629` bits。

### 知识增量

- H13 **SUPPORTED**:双头分层目标比内容基线多 291 命中(+1.17 pp),且保持 occupancy。
- H20 **REFUTED**:分层双模体仍低于普通扩散坐标 0.67 pp;L1 改善无法弥补 L3 首失上升。
- H15 **INCONCLUSIVE**:L2 覆盖 98.3%,缺口不来自行覆盖,而来自 L2→L3 的区分度。

### 复核

`tools/iteration/replay.py`:13/13 PASS(SID 链 + 独立归约 R@5/R@10/NDCG + 5 个 artefact 哈希)。

交付:`results/research/issue489/VERDICT.md`、`stage3_analysis.json`、`HYPOTHESES.json`、`RUN_LOG.md`。
提交 `86fc9aa059a159788f70d147a561b03eb7bc87df`。
