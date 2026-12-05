# Issue #704 — Guided SID 对齐版完整 Stage2 / Stage3 实跑

## 结论

按 Issue 固定身份完成一次正式 Stage2（1000 epochs、单卡、global batch 4096、seed 42）和一次正式冻结 Stage3（generation `Dec-06-2026_09-31-38`，150 epochs、world 1、train batch 4096、infer 512、beam 20、seed 42）。Stage2 使用提交 `bba98ac72c778ee521ca41fbd11ecef90e5cc0e3` 的机制源码与配置；Stage3 导入完整快照 `9956a50d6d8dc8f9af4ec979250c6e892f02f33e`，trainer/beam SHA 分别为 `a0780aa6…` / `22632b0c…`。测试 n=24,772：R@10 **0.0861860**、R@5 0.0722590、NDCG@10 0.0662955、NDCG@5 0.0617864。该结果高于 §25 的 0.065 采纳线，低于冻结欧氏基线 0.1036；按十机制规则只作 `experiment_records`，不改变 `ALIGNED` 判定。

## Stage2

| 项 | 值 |
|---|---|
| run ID | `stage2_5bc6c48c13b34065a084baf417ebde28` |
| 候选提交 | `bba98ac72c778ee521ca41fbd11ecef90e5cc0e3` |
| 候选源码 digest | `e55a7b75cf30b9951bd77a6312c9fe99bc24265211d2a040fa25cb5945f5ea51` |
| 实际 run 源码快照 digest | `e91b2b9435162894c139e5195b4ef268dedbb7869697e6c524251ed7e345c132` |
| 快照 vs 候选机制文件 | 除框架 `execution_entry.py`/测试/缓存外 **逐文件一致** |
| 配置 SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| 协议 | single-gpu，world 1，batch 4096/步（global 4096），1000 epochs，seed 42 |
| Stage2 checkpoint | `…/result/rqvae_best.pth`，SHA-256 `a02abb58c67d18a1ab18464d9d8d93312d89fbd0da5f53fc1335cc3469d1ffd5` |
| 最终 SID | `…/result/item_sids.json`，SHA-256 `89b86fe02dc5181362fc45640a53c7e8190826d7ad6e368d7992aaf3ff2a8eef` |
| 行宽 / 商品 | 4 / 9,922；完整 SID 唯一 9,922 |
| 三码唯一 / 最终 L3 collision | 8,201 / **0.1734529** |
| 逐层占用（前三码） | **256 / 92 / 130** |
| 训练终点 raw collision | 0.1730498（raw 三码 8,205） |

### 导出闸门的已记录缺陷与修正

`stage2_start` 完成训练后自动运行 `export_check --rewrite`，但该实现调用 `model.get_indices(vectors)` 时没有传入 Guided 的属性首码，导致它把正确 SID 改写成未强制首码的表：首码只有 252 个值，5,244 个商品的 L1 与冻结桶表不同（`item_sids.gate_no_forced.json`，SHA-256 `fdc943f8…`）。该表已保留为证据，未用于 Stage3。

随后以同 checkpoint、显式 `first_codes=guided_sid_buckets.npz["buckets"]` 重新导出：**首码与冻结桶表 9,922/9,922 逐项一致，唯一首码 256 个**；扩展第四码后完整 SID 唯一 9,922。修正表的 `export_manifest.json` 绑定 checkpoint/SID SHA，`tokens_match=true`；SHA-256 `0a9a4051b317f1b0f8eb0364141cab247df4e2aecc89d255a813ed94cea40d24`。首码映射未改动，也未改训练源码。

### Stage2 证据

- summary：`results/research/issue704/stage2_summary.json`
- 训练 metrics/logs：`results/stage2_RQ-VAE/_runs/stage2_5bc6c48c13b34065a084baf417ebde28/TIGER_2018_guided_rq/result/logs/`
- export manifest：同目录 `export_manifest.json`
- 桶表 SHA-256：`8afbcf7b736c87c65461ae68b95e41b42bf94420cf8d9e7127b71f8b20761f53`
- 属性/训练输入 SHA-256：`00fe0997…` / `813b24be…`

## Stage3

| 项 | 值 |
|---|---|
| 快照 | `9956a50d6d8dc8f9af4ec979250c6e892f02f33e` |
| trainer SHA-256 | `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` |
| sid_beam_search SHA-256 | `22632b0cf42d4cd4c43ca089ab4b5a77e5472aaf00c308d4e87c8449106a8df6` |
| generation / run ID | `Dec-06-2026_09-31-38` |
| 协议 | single-gpu，world 1，train 4096，infer 512，150 epochs，seed 42，beam 20；NO_EVAL=True，SKIP_TEST=False |
| SID SHA-256 | `89b86fe0…`（与 Stage2 最终表一致） |
| Stage2 checkpoint SHA-256 | `a02abb58…` |
| Stage3 checkpoint | `…/ckpt/Amazon_2018_Instruments/Dec-06-2026_09-31-38/HG_Rec_best.pth`，SHA-256 `038f51accf97ba26535aaf35c925f86cccce6f08ded1b30b5bff86fb28dedd34` |
| test_final.json | 同目录，SHA-256 `58c5e07facd5a4c2205419a2787544d440ddcd0bbd7a16e24e6eeeb42e4db6ff` |
| HG_Rec.log | SHA-256 `daffeb1cb228001ac336019979b7eb66ab9caa3bc08b233fdd9257b5092e5046` |
| training_metrics.jsonl | SHA-256 `ec1ef36e725ec5b12d0eb9258cdcb2c207df81f255c3bfd7154eea05dee89955` |
| predictions/rank0.jsonl | SHA-256 `3b9fa42ba33ae74ae8ef24137f1d54121b0183bb64df4eba76df88f4f47eda8e` |

### 测试结果（n=24,772）

| 指标 | 值 |
|---|---|
| Recall@5 | 0.0722590020991442 |
| **Recall@10** | **0.0861860164702083** |
| NDCG@5 | 0.06178637949191328 |
| NDCG@10 | 0.06629547799011179 |

### 作废的首次 Stage3 尝试

`Dec-06-2026_09-25-43`：使用上述未强制首码的闸门表启动，发现后停止在早期 epoch，未完成测试；其生成目录保留但不作为本次结果。正式结果只来自修正 SID 后的 `Dec-06-2026_09-31-38`。Stage3 训练和测试日志在 `results/stage3_T5Train/TIGER_2018_guided_rq/logs/Amazon_2018_Instruments/Dec-06-2026_09-31-38/`。

## 证据与边界

- 机器汇总：`results/research/issue704/evidence.json`（Stage2/Stage3 身份、协议、哈希、指标、首码检查全通过）。
- 快照运行器：`results/research/issue704/run_snapshot_stage3.py`（导入前校验 trainer/beam SHA；单卡协议）。
- SID quality gate：collision **0.17345 < 0.40**；quantisation error **1.122**、effective rank **17.36** 为越界诊断告警，按 §89 不阻断 Stage3。
- 本轮只跑一次正式 Stage2 和一次正式 Stage3；未调参、未重复 seed、未跑消融。首次无效 Stage3 已明确作废。
- 十机制判定仍为 `ALIGNED (10/10)`；0.086186 只是实验记录，不改变机制对齐结论，也不声称 `REPRO_PASS`。
