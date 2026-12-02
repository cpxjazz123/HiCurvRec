## 结论:#488 全链完成 —— 三角形模体谱坐标显著优于纯内容基线,但仍低于普通扩散坐标

单次正式运行,无重跑、无多种子、无消融(§19g)。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `TIGER_2018_graphm3_rq`,从冻结基线逐文件复制;`PROVENANCE.json` 记录 17 文件哈希与 diff |
| 测试 | `41 passed`(`tests.txt`);四卡 gloo smoke `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| Stage2 | run `stage2_f0f28598ff2844e39eb9852b063419a3`,四卡 1024/rank、global 4096、1000 epoch、seed 42,wall 51.6 s |
| 目标 | `motif_tri_coords.npz` `25cc820c…`;73,447 模体边、204,756 三角形;有效 7,852 / 掩码 2,070 |
| SID | sha256 `30acf863…`;碰撞 `0.071256`;occupancy `239/256/256`(最大桶 `210/286/110`);`l1_hard_er=13.4357` |
| 准入 | `allow=true`(collision 0.0713 < 0.40,quant 0.0590,rank 4.04) |
| Stage3 | `Dec-02-2026_19-35-59`,150/150 epoch、四卡、beam 20;同次运行轨迹 |
| Stage4 | `PASS`、`archive_ready=true`、`issues=[]` |
| R2 | `r2:genrec/197/` 六件套已上传并校验 |

### 指标(同一 24,772 行)

| 对照 | 命中 | R@10 | 差 |
|---|---:|---:|---:|
| 本候选 | 2,468 | `0.09962861295010496` | — |
| `base_rq`(内容基线) | 2,093 | `0.08449055385112224` | **+375(+1.51 pp)** |
| R2 163 `graphcoord` | 2,550 | `0.10293880187308252` | −82(−0.33 pp) |
| R2 123 `beh_rq` | 2,566 | `0.1035846923946391` | −98(−0.40 pp) |

L1/L2/L3/整 SID 首失 `12,271 / 8,104 / 1,161 / 768`;条件 `L2|L1=0.3517`、`L3|L2=0.7360`。
对比 R2 163:L1+L2 首失几乎相同(12,271+8,104 vs 12,318+8,108),差距集中在 L3(1,161 vs 1,038)
与整 SID(768 vs 758)——即模体过滤丢掉的 2,030 个无三角商品削弱了细层区分度,而不是码本坍缩。

### 知识增量

- H10 **SUPPORTED**:三角模体谱坐标经基线读出头即可比内容基线多 375 命中(+1.51 pp)。
- H19 **REFUTED**:完全替换普通扩散坐标后仍比 R2 163 低 0.33 pp;三角过滤的 79.1% 覆盖是主要代价。
- H11 **SUPPORTED**:occupancy `239/256/256` 与基线同带,未出现 #485 那种 L1 坍缩。
- H12 **REFUTED**:79.1% 覆盖并未使正结论不可判;仍能稳定测出 +1.51 pp。

### 复核

`tools/iteration/replay.py`:13/13 PASS(SID 链 4 项 + 独立归约 R@5/R@10/NDCG + 5 个 artefact 哈希)。
`audit_loss=0.045208`、`audit_swap_delta=6.308e-05` 由 `graphcoord_head.json` 记录并与 checkpoint 绑定。

交付:`results/research/issue488/VERDICT.md`、`stage3_analysis.json`、`HYPOTHESES.json`(H10/H11 SUPPORTED,
H12/H19 REFUTED)、`RUN_LOG.md`。提交 `9aa21941b58c1ad96febc80028c6f3df5bf31fdb`。
