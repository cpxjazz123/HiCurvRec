# Issue #378 run log — frozen graph-diffusion coordinates + hard-quantized linear readout

- Issue: https://github.com/cpxjazz123/HiCurvRec/issues/378
- Title: Train RQ-VAE hard quantized representations to predict frozen graph diffusion coordinates
- Body: `results/research/issue378/ISSUE.md`, sha256 `de6bcea6c1403b80f54d1928ece8d7e0a05de926ea91b684f938e6c8f70910a4`
- Started: 2026-12-01 (Asia/Melbourne)
- Candidate arm: `stage2_RQ-VAE/TIGER_2018_graphcoord_rq`
- Frozen source: `stage2_RQ-VAE/baseline/TIGER_2018_beh_rq`

## INFRA_MODE = FROZEN

The issue does not contain an authorization to create or repair public infrastructure. It asks to save the
mechanism's production code and its derived target; that is mechanism evidence, not a new public asset. The
graph, item table and training table are read from the frozen inputs. `assets/` binaries are not modified.

Consequence: only `stage2_RQ-VAE/TIGER_2018_graphcoord_rq/`, its dedicated tests and
`results/research/issue378/` may change. `tools/`, `assets/`, the frozen baselines and the Stage3 entry are
read-only. The two arms that were already top-level when this issue started are handled per §1.0a:
`TIGER_2018_finehop_rq` is archived; `TIGER_2018_letter4_rq` stays active because another worker is
advancing it for open issue #357, and §1.0a forbids archiving a mechanism that is still being advanced.

## Training decision

**Training is required.** The issue title says "Train ..."; the acceptance items include the real
hard-quantized readout, nonzero encoder/head gradients, coverage, per-level occupancy and maximum bucket.
Those cannot be produced from the existing artifacts — they need new Stage2 weights and a new SID. Stage3 is
then run under the frozen 2018 protocol because that is the only downstream judgment used by this repository.
Layout is **single-card** per the issue's final sentence ("冻结单卡口径"); the Stage2 global batch is the
baseline's 4096, seed 42, 1000 epochs. No early stop, no seed search, no ablations.

## Frozen data identities

| input | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| `results/stage0_build_parquet_2018/items.parquet` | `bec0dd070b4eb480413c84feeb7ab914ebb07ce0df6a43bfa8855aecc6143cc5` |
| `stage1_GeneEmbedding/output_2018/sentence_t5.npy` | `9203455102bb827891dd201add6c4fc6e479beadae4e9e055e6060befbf90a4b` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d` |
| `assets/behavior_graph_2018/metadata.json` | `7b6ccc7f6d78498aad8a269cddfd0b47bcd3467ffd9b211167c4352012c08fa2` |

## Acceptance checklist (verbatim issue requirements mapped to C1..C12)

| id | 判据 | 阈值 / 口径 | 数据 | 证据落点 |
|---|---|---|---|---|
| C1 | 冻结训练图构造 A:S=D^-1/2 A D^-1/2、G=S+0.5S² 去对角;32 维截断 SVD、seed 42、确定性符号规则;非孤立行逐列中心化+标准化 | 目标可由固定输入逐行复算;图/表/映射/代码指纹保存 | 2018 train 图 | `graph_coords.npz` + `graph_coords_meta.json` + `results/research/issue378/build_graph_coords.py` |
| C2 | 替换原 beh 与 #376 扩散共分配监督;独立线性读出器读最终累计硬量化向量 | 代码中不存在 behavior-contrastive 或 diffusion-KL 项 | 候选树 | `train_rqvae.py`、`graphcoord.py` |
| C3 | Huber(delta=1),各分量取均值;行为项 ramp;权重上限 0.02 | 公式与常量写死;ramp 从 epoch 500 到 1000 | 训练日志 | `CONTRACT.md`, `training_metrics.jsonl` |
| C4 | 线性头经现有优化器训练,且与 SID 导出解耦 | head 不出现在导出/评估路径,不写入 checkpoint 的导出模型 | 候选树 | `train_rqvae.py`, tests |
| C5 | 固定输入目标逐行可复算 | 重算 `coords = (raw-mu)/sd`;连续两次构建哈希一致 | 目标文件 | `test_graphcoord_known.py`, `VERIFY_TARGET.json` |
| C6 | 孤立行不更新读出器或编码器 | 仅孤立行的 batch: aux loss = 0, head/encoder grad = 0 | 真实图 | `MODULE_CHECKS.json` |
| C7 | 头与 encoder 均收到非零有限梯度;使用硬量化输出而非连续旁路 | 真实模型 + 真实 batch;`quantized == Σ embed_code(tokens)`;梯度有限非零 | 真实数据 | `MODULE_CHECKS.json`, grad tests |
| C8 | 小图保持锚点一步边;改变二跳连接时 G 行与坐标几何变化 | 小图手算;子空间/距离处理符号与重根 | 合成图 | `test_graphcoord_known.py` |
| C9 | 固定权重替换合法目标时损失和梯度有响应 | loss 改变且 head grad 改变 | 合成/真实 | `test_graphcoord_mutation.py` |
| C10 | 关闭辅助项时公共损失与导出一致 | weight 0 → loss = recon+quant, SID/export 路径不变 | 合成 + smoke | `test_graphcoord_grad.py` |
| C11 | coverage、各层码本占用与最大桶可观测 | 全 9,922 商品;逐层 unique/max bucket;写入 metrics 与 stage2_metrics | 正式 run | `training_metrics.jsonl`, `stage2_metrics/*.json` |
| C12 | KMeans 显式 `random_state=42`;冻结单卡口径 | 源码常量;Stage2 world_size=1、genrec_env_v2;Stage3 单卡 | 正式 run | `INFRA.md`, `MODULE_CHECKS.json`, run logs |

## Mechanism modification scope

- `stage2_RQ-VAE/TIGER_2018_graphcoord_rq/`: ARM_NAME, `graphcoord.py`, `graphcoord_reference.py`,
  `train_rqvae.py`, `model/model.py` (return the public cumulative quantized tensor), `model/layers.py`
  (the issue-required KMeans `random_state=42`), `build_targets.py`, and mechanism tests.
- `results/research/issue378/`: target metadata, diagnosis, hypotheses, module checks, metrics and reports.
- Public infra, frozen baselines, `assets/` binaries, Stage3 entry and the Stage3/2 launchers: untouched.

## Evidence and progress

- `INFRA_BASELINE.json`: protected-component snapshot at round start (244 files).
- `INFRA.md`: asset reuse, archive decision, interpreter/GPU facts.
- `DIAGNOSIS.md` / `HYPOTHESES.json`: root-cause diagnosis and inherited hypotheses.
- `CONTRACT.md`: frozen math and data contract.

## Stage2 results

Formal four-card (issue #380 corrected global batch; the evidence used downstream):
- run_id `stage2_397339a04d674235a5abc8bdffe3caaa`; 1000 epochs, seed 42, **world_size=4**, per-rank 1024, accumulation 1, **global batch 4096**, 49.2 s.
- target digest `3b77e7b0…`, coverage 0.999093; graph term weight 0 → 0.02 from epoch 500 to 1000.
- final SID sha256 `6b1509f4909c0d8e9a67453652309786f5566360d6cb7e855dec6e1c486c933d`; collision 0.037089.
- occupancy L1/L2/L3 = 250/256/256; max bucket 245/211/89.
- §63 record: `results/stage2_RQ-VAE/TIGER_2018_graphcoord_rq/stage2_metrics/6b1509f4909c0d8e9a67453652309786f5566360d6cb7e855dec6e1c486c933d.json`.
- head sidecar `graphcoord_head.pth` sha `88d61a48…`; state-dict sha `e478f8cb…`; audit loss 0.134314, swap delta 4.576e-05; `HEAD_VERIFY.json` PASS.
- Stage3 gate: collision 0.0371 < 0.40; quant error 0.106 (warning), effective rank 8.80 (warning); allowed without waiver.
- Stage3 generation `Dec-01-2026_15-53-24`: batch 1024/rank, global 4096, R@10 **0.10293880187308252**; decode_trace rank_mismatches 0; R2 163.

Earlier four-card batch-16384 runs (`stage2_bb6510…`, generation `Dec-01-2026_15-26-19`, R@10 0.09426, R2 162)
are superseded by issue #380 and remain as diagnostic history.

Single-card layout diagnostic (not the formal evidence): run `stage2_82f2172425bb4360aff57c47d723b570`,
collision 0.065914, occupancy 125/254/256. The first Stage3 launch used this layout and was stopped when the
owner corrected the layout requirement; it produced no test result.

