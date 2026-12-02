## 结论:#485 全链完成,结果为负(相对 R2 163 / R2 123)

单次正式运行,无重跑、无多种子、无消融(§19g)。全部头条数字从原始产物重算。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `TIGER_2018_graphsq_rq`,从 `baseline/TIGER_2018_graphcoord_rq` 逐文件复制;`PROVENANCE.json` 记录 18/13 文件哈希与 4 改动 + 4 新增 |
| 机制测试 | `37 passed`,exit 0(`tests_r1.txt`);四卡 gloo smoke `DDP_OK world=4`(`ddp_smoke_r1.txt`) |
| Stage2 | run `stage2_issue485_r1`,四卡 1024/rank,global 4096,1000 epoch,seed 42;sq 轨迹 501/750/1000 = `2e-05/0.398651`、`0.005/0.103295`、`0.01/0.035830` |
| SID | sha256 `5c22f22a…`;三层碰撞 `0.327353`;occupancy `72/249/256`,最大桶 `5217/486/69`;准入 `allow=true`(0.3274 < 0.40) |
| Stage3 | `Dec-02-2026_18-55-00`,150/150 epoch,四卡,beam 20;同次运行轨迹 `rank_mismatches=0` |
| Stage4 | `verdict=PASS`、`archive_ready=true`、`issues=[]`(`stage4_audit.json`) |
| R2 | `r2:genrec/195/` 六件套已上传并校验(`r2_upload.txt`) |

### 指标(同一 24,772 行)

| 对照 | 命中 | R@10 | 差 |
|---|---:|---:|---:|
| 本候选 | 2,099 | `0.08473276279670595` | — |
| R2 163 `graphcoord` | 2,550 | `0.10293880187308252` | −451(−1.82 pp) |
| R2 123 `beh_rq` | 2,566 | `0.1035846923946391` | −467(−1.89 pp) |

L1/L2/L3/整 SID 首失 `195 / 11,341 / 9,873 / 1,264`;条件 `L2|L1=0.538552`、`L3|L2=0.254080`。
L1 首失异常低是因为 L1 码本坍缩到 72/256(最大桶 5,217);绝对 L2 首失比 R2 163 多 3,233 行,
`L3|L2` 从 0.761 跌到 0.254,L3 碰撞 `0.327353`(R2 163 为 `0.036686`)。

### 机制中间量与知识增量

- 4-环读出确实作用到了 L2 硬码:目标 `y_sq` 的 L2 码间方差占比从冻结 GraphCoord SID 的
  `0.289361` 升到 `0.945650`(`l2_target_alignment.json`)。
- 但 L2 结构对齐没有换来检索收益:L2 首失反而增加 3,233 行,H6(本单主假设)与 H9 被否定。
- L1 坍缩是否由 sq 梯度导致 **INCONCLUSIVE**:坍缩与 sq 激活在时间上重合(epoch 500 的 223 →
  1000 的 72),但同机制 GraphCoord 不同运行本身末态 L1 = 110/125/250,§19g 不允许消融区分。
- `sq_audit_swap_delta=6.92e-05` 是"单行目标 +1.0"的敏感性,不是码本互换,不能当作码同一性证据。

### 复核

`tools/iteration/replay.py` 全 PASS:SID 链 4 项、独立归约 R@5/R@10/NDCG、5 个 artefact 哈希;
`sq_audit_loss` 独立重建 `0.0362360`(记录 `0.0362522`,float64/float32,容差 `1e-4`);
归档 checkpoint 的 state-dict 哈希 `3e77e28a…` 与审计时一致(仅序列化被 export 重写)。

### 交付

`results/research/issue485/VERDICT.md`(逐条验收 + 已排除解释 + 关闭检查)、`HYPOTHESES.json`
(H6/H9 REFUTED、H7 SUPPORTED、H8 INCONCLUSIVE)、`RUN_LOG.md`、`stage3_analysis.json`。
提交 `64099c4a322c6739462df244453e76ac0e81e9ac`,本地与远端 main 同 SHA。

结论:实现与协议正确,指标为负,属有效实验结果;按单次运行口径关闭。
