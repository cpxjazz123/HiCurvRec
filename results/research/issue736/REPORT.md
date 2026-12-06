# Issue #736 — Rotation Trick 整组机制对齐与回归

## 固定身份
- ARM：`stage2_RQ-VAE/reproduce/TIGER_2018_rot2_rq`
- 候选提交（本轮修复）：`7e92c727cb396f37bb81a8ef27b3bbd0346a6ac4`
- 源摘要：`4467b182020a348c696da6e21ad7ae2fbb1584249a03c431fe44a9217fb785fa`
- 配置 SHA-256：`1a236440215c87051bd920e98bf9828b32e14fec3bbf0919a3f4593e8e35fc19`
- 参考：`arXiv:2410.06424v2 + cfifty/rotation_trick@99104924`
- 证据：`results/research/issue354/mechanism_evidence/TIGER_2018_rot2_rq/alignment/7e92c727cb39__1a236440215c__issue736.json`

## 修复：单卡分块权重
`train_rqvae.py` 的旧循环使用 `n_chunks = len(loader)` 与 `(loss / n_chunks).backward()`；`4096 + 4096 + 1700` 的尾块因此获得过高的单商品权重。已新增：

```python
def chunk_loss_share(loss, chunk_items, epoch_items):
    return loss * (float(chunk_items) / float(epoch_items))
```

训练循环按 `chunk_items / epoch_items` 累加总损失，并同步按商品份额记录 loss/recon；epoch 汇总改为 `sum(shares)`。

## 数值验证（固定硬选码、同一权重、同一输入）
| split | 新规则 loss 误差 | 新规则全参数梯度误差 | 旧规则 loss 误差 | 旧规则全参数梯度误差 |
|---|---:|---:|---:|---:|
| 2+1 | `5.96e-8` | `2.98e-8` | `7.17e-2` | `1.23e-1` |
| 1+2 | `0.0` | `1.49e-8` | `1.55e-1` | `2.36e-1` |

新规则在 `<1e-6` 内与单批全量参考一致；旧规则偏差超过 `1e-4`，证明尾块偏差真实存在。测试文件：`tests/test_chunk_weighting.py`（4 tests）。

## 机制回归
- 完整 rot2 pytest suite：**23 passed**（rotation STE/rotation matrix/antipodal/commitment/单次重建旋转/factory/chunk）。
- 真实入口 one-epoch：`check_entry` **PASS**，`collision=0.036686`，导出 SID；日志 `results/stage2_RQ-VAE/_conformance/TIGER_2018_rot2_rq/smoke_run.log`。
- `audit_ten.py`：**10/10 ALIGNED**，Rotation 当前证据绑定本轮提交与配置。

## 约束
未启动完整 Stage2 或 Stage3，未调参，未提分。仅修复单卡分块权重并完成最小机制回归。
