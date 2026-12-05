# Issue #687 — QuaSID Eq. (5b) 按商品与残差层求和量化平方误差

## 固定身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq/` |
| 修复前候选 | `a925b9b6d28a40ccb9e77ebf3d0e3ad85016e512` |
| 配置 SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| 结构 | `VQ_TYPE=vq`、3 层、潜向量 32 维、β=0.25 |

## 偏差与修复

- 旧 `codebook_loss`/`commitment_loss` 使用 `F.mse_loss`,把商品维与潜向量维一起平均;`quantization_total` 再按层数平均。
- QuaSID 式 (5b):`L_rq = (1/|B|) Σ_i Σ_l [ ||sg[r_i^(l-1)]-q_i^(l)||_2^2 + β||r_i^(l-1)-sg[q_i^(l)]||_2^2 ]`。
- 修复:两项均返回逐商品平方 L2 范数(对潜向量坐标求和);`quantization_total` 对残差层求和、对商品平均。β、两侧 stop-gradient、硬选码/残差/导出路径不变,无补偿系数。

## 实测对照

真实小配置 RQVAE(3 层、6 维潜向量、种子批次)与真实 criterion:

| 检查 | 结果 |
|---|---|
| 式 (5b) 值与独立参考(逐商品/逐层重算) | 误差 ≤ 1e-6 |
| 旧 MSE 归约的缩放差 | 新/旧 = L·D = 18(本配置);树配置 D=32 ⇒ 96× |
| 各层误差不同 | 三层 codebook 误差互不相同(非退化案例) |
| 剪裁前直接梯度 vs 独立参考(含 STE 残差推进) | encoder/codebook 误差 ≤ 1e-6 |
| 停止分支 | codebook 项对 latent 梯度为 0;commitment 项对 quantized 梯度为 0 |

回归:#686 Swing 来源与分数、#657 同 trigger 掩码/双塔两侧梯度、CVPM 同商品与双向正对、HaMR 全碰撞 hinge 全部保持;QuaSID 测试 16/16 通过。相对基线 `a925b9b`,仅三个 loss 文件与新增测试变更,训练入口与模型/量化器未动。

未运行完整 Stage2/Stage3。

## 证据

`results/research/issue687/alignment_check.py`、`eq5b_alignment.md`;对齐证据 `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/a925b9b6d28a__00ed04f4b50e__issue687.json`。
