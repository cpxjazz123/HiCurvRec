# Issue #677 — LETTER 正则使用实际训练批次及其量化结果

固定 ARM:`stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq/`。修复前 `a1e0ddfc4ff1`,修复提交 `0f15a6b132d8`;配置 SHA-256 `00ed04f4b50e…` 不变。

## 偏差

- 作者 `Trainer._train_epoch` 用同一批次的 `data, emb_idx` 与同一次量化计算并反传组合损失;CF 项读取该批次商品行。
- 旧候选数据加载器只返回 embedding,`LetterAux.step(raw_module, epoch)` 每 epoch 独立抽取 256 个商品,自行编码/量化一次后追加梯度;正则项与实际训练微批次、实际量化结果没有逐批绑定。

## 修复

- 数据加载器保留真实商品 ID:`TensorDataset(train_embeddings, train_ids)`。
- `RQVAE.forward(..., return_quantized=True)` 额外返回本次前向的累计量化向量;训练循环对每个真实微批次取 `(batch, batch_ids)`、同一次前向的 `quantized` 与各层硬 `tokens`。
- `LetterAux.auxiliary_loss(raw_module, batch_ids, quantized, tokens, epoch)`:Eq.(3) 用该批次的 `quantized` 与 `collab[batch_ids]`;Eq.(4) 用该前向的硬索引对应的 pre-STE 码字;返回固定系数加权和。
- 训练循环:`total = CRITERION(loss) + aux_loss`,`(total / n_chunks).backward()` 单次反传;删除独立辅助商品批、游标与 `next_batch`。
- 不变:公式、`COEFF_COLLAB=0.10`/`COEFF_DIV=0.01`、#674 首轮启用、聚类与同簇采样、每 epoch 累积/单次优化步、公共裁剪、硬选码与 SID 导出、冻结协议。

## 修复前后对照

两个互不相交的 64 商品微批次 A(17–80)、B(91–154),以及批外见证商品(81–144 参照为交叉项)。

| 项 | 修复前 `a1e0ddf` | 修复后 `0f15a6b` |
|---|---|---|
| 正则批次来源 | 独立抽取 256 个商品 | 当前微批次 |
| 与 A/B 的重叠 | 51/64、52/64,不是任一批次 | 精确绑定 |
| Eq.(3) 值与 A 参考 | 5.72056 vs 4.35342(差 1.36714) | 4.353420 = 参考 |
| Eq.(3) 值与 B 参考 | 5.72056 vs 4.33626(差 1.38431) | 4.353420 vs B 交叉 4.306554(差 0.046866) |
| 联合反传 vs 独立参考 | — | 最大梯度误差 0 |
| 首批硬码改变对多样性 | — | div 随本前向索引变化(差 > 1e-6) |

## 真实入口 smoke

在 `results/research/issue677/smoke_entry.py` 以冻结超参运行 **1 个完整 epoch**(单卡,非完整 Stage2):

- `loss=0.00052522`、`recon=0.00050410`、`collision=0.040617`(raw_unique 9519/9922);
- 导出 `raw_shape=(9922, 3)`,`sid_shape=(9922, 4)`,unique 9922;退出码 0,epoch 用时 9.276 s。

## 回归

- #656 六项(受限聚类、Eq.(4) 值、仅码本多样性梯度、原始内积协同、批内 CF 行、真实路径梯度)全部通过。
- 首轮/次轮启用、单次反传=基础+加权两项、硬选码 `argmin`、`rq.state_dict` 重载 token 一致、真实入口 1 epoch 全部通过。
- LETTER5 测试 8/8 通过。配置未变;未运行完整 Stage2 或 Stage3。

## 产物

- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_letter5_rq/alignment/0f15a6b132d8__00ed04f4b50e__issue677.json`(ALIGNED,含前后源码 SHA-256)。
- 检查器:`results/research/issue677/alignment_check.py`;对照表:`results/research/issue677/letter_batch_binding.md`;smoke 日志:`results/research/issue677/smoke.log`。
