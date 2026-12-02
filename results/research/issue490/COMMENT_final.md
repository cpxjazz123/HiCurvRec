## 结论:#490 全链完成 —— 割裂度门控优于内容基线,但未超过普通扩散坐标

单次正式运行,无重跑、无多种子、无消融(§19g)。

### 链路状态

| 段 | 结果 |
|---|---|
| 实现 | `TIGER_2018_graphgate_rq`;保留原 32 维扩散坐标与读出头,仅把 Huber 均值改为按 `g(v)` 加权 |
| 测试 | `37 passed`;四卡 gloo smoke `DDP_OK world=4 loss=1.63094532 coord=0.00846728`;新增“强根标记”回归测试 |
| 门控 | `gate_weights.npz` `bac8b8de…`;有效节点均值 `1.0`,范围 `0.3659–1.6400`;Pearson `0.012797`、Spearman `0.048397` |
| Stage2 | run `stage2_c631534e9ded4166ad6a4038d3ff023c`,四卡、global 4096、1000 epoch、seed 42 |
| SID | sha256 `087aaa2e…`;碰撞 `0.037089`;occupancy `252/254/256`;`l1_hard_er=17.2585` |
| 准入 | `allow=true`;两条诊断告警(quant `0.1047`、effective rank `8.93`),按 §89 不阻断 |
| Stage3 | `Dec-02-2026_20-05-25`,150/150 epoch、四卡、beam 20;同次运行轨迹 |
| Stage4 | `PASS`、`archive_ready=true`、`issues=[]` |
| R2 | `r2:genrec/199/` 六件套已上传并校验 |

首派 `stage2_d69f7f79…` 因 `graphcoord.repo_root()` 弱标记被 `results/results` 镜像误导而失败;
已在候选内改为用强根标记解析坐标目标并补回归测试,随后重跑成功(RUN_LOG 有记录)。

### 指标(同一 24,772 行)

| 对照 | 命中 | R@10 | 差 |
|---|---:|---:|---:|
| 本候选 | 2,419 | `0.09765057322783788` | — |
| `base_rq` | 2,093 | `0.08449055385112224` | **+326(+1.32 pp)** |
| R2 163 `graphcoord` | 2,550 | `0.10293880187308252` | −131(−0.53 pp) |
| R2 123 `beh_rq` | 2,566 | `0.1035846923946391` | −147(−0.59 pp) |

L1/L2/L3/整 SID 首失 `12,821 / 7,777 / 1,025 / 730`;条件 `L2|L1=0.3493`、`L3|L2=0.7544`。
相对 R2 163:L2 首失减少 331 行、整 SID 首失减少 28 行、L3 基本持平(1,025 vs 1,038),
但 L1 首失增加 503 行(12,821 vs 12,318),净损失 131 命中。

### 机制中间量

- `audit_loss=0.130296`、`audit_swap_delta=3.268e-05`;坐标覆盖 `0.999093`。
- occupancy `252/254/256`;L3 碰撞 `0.037089`;refinement gain `0.9040` bits。
- 门控在 epoch 501 生效(`graph_loss` 8.35e-06 → epoch 1000 的 2.60e-03),权重 ramp 0→0.02。

### 知识增量

- H17 **SUPPORTED**:纯样本重加权比内容基线多 326 命中(+1.32 pp),且没有引入新的梯度目的地。
- H21 **REFUTED**:仍低于 R2 163 0.53 pp;L2 的收益不足以抵消 L1 的损失。
- H18 **REFUTED**(不是惰性):L2 首失下降 331 行、L1 上升 503 行,门控确实改变了分层分解。
- H16 **REFUTED**:门控与度数的相关性 `0.0128/0.0484`,不是流行度代理。

### 复核

`tools/iteration/replay.py`:13/13 PASS(SID 链 + 独立归约 R@5/R@10/NDCG + 5 个 artefact 哈希)。

交付:`results/research/issue490/VERDICT.md`、`stage3_analysis.json`、`HYPOTHESES.json`、`RUN_LOG.md`。
提交 `5faf4391f9cd557fefb322141bd2f603ff6dc2e4`。
