# Issue #688 — QuaSID 末层硬选码在训练、HaMR 与导出统一

## 固定身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/` |
| 修复前候选 | `faa5692ad0f553d2c4f18a0737c21279234b09e8` |
| 配置 SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| 末层配置 | `SK_EPSILON=0.003`、`SK_ITERS=50`(三层 VQ) |

## 偏差与修复

- 旧 `VQLayer._indices` 在 `self.training and use_sk` 时对末层距离矩阵做 Sinkhorn 联合归一化后按行 argmax;评估/导出传 `infer_use_sk=False` 用逐行最近邻。训练前向与 HaMR 的 `rq(z.detach())` 处于训练模式,因此末层码与评估/导出不一致,且同一商品的码会随批次其他商品改变。
- 修复:`_indices` 仅在显式 `infer_use_sk=True` 时使用 Sinkhorn;训练、HaMR、评估与导出统一为逐商品最近码字。前两层选码、残差推进、停止梯度位置、β 与损失系数不变。

## 实测

确定性输入(两个 latent 均更接近末层码 0):

| 检查 | 结果 |
|---|---|
| 旧训练末层码 vs 评估/导出 | `[0,0,0],[0,0,1]` vs `[0,0,0],[0,0,0]` |
| 旧码的批次依赖 | 单独 item2 的末层码 `0`,同批时为 `1` |
| 新训练/评估码 | 均等于逐行 argmin;置换后按商品 ID 恢复 |
| Hamming 资格 | 同一对商品旧 Hamming 1(partial)→ 新 0(full) |
| 式 (5b) 数值 | 旧/新不同,差异仅来自被纠正的末层硬码 |
| 真实 RQVAE | 训练前向、HaMR 取码、评估/导出与独立参考 L-token SID 逐位一致 |
| 训练 vs 评估的损失值与剪裁前梯度 | 误差 ≤ 1e-6(dtype float32) |

回归:#687 式 (5b) 归约、#686 Swing 正对、#657 同 trigger 掩码/双塔梯度/CVPM 全部保持;QuaSID 测试 20/20 通过。相对基线 `faa5692`,仅 `model/layers.py` 与新增测试文件变更。

未运行完整 Stage2/Stage3。

## 证据

`results/research/issue688/alignment_check.py`、`hard_codes_alignment.md`;对齐证据 `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/faa5692ad0f5__00ed04f4b50e__issue688.json`。
