# Issue #811 — HiD-VAE 实现与对齐合同

## 固定身份

- ARM: `stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq`
- 起点: `stage2_RQ-VAE/baseline/TIGER_2018_beh_rq`（冻结基线逐文件复制，移除基线行为对比机制）
- 论文: `arXiv:2508.04618v2`；`reprodce_data/md/20_HiD-VAE.md`
- 官方仓库: 无可用（`reprodce_data/SOURCES.md` 记录匿名链接 HTTP 410）
- 参考路径: `paper`（无作者代码，逐条对照论文公式）

## 机制映射（论文 → 候选树）

| 论文 | 实现 |
|---|---|
| RQ-VAE: `z_0=E(x)`, `e^(l)=q_l(r_{l-1})`, `r_l=r_{l-1}-e^(l)`, `z_q^(l)=Σ_{j≤l}e^(j)` | `hidvae.rq_forward_levels` 直接走冻结 `model/layers.py` 的三层 RQ，返回每层累计 `z_q^(l)`、残差与码字 |
| `L_recon = ||x-D(z_q^(L))||_2^2` | `hidvae.squared_l2_reconstruction`（逐商品平方 L2 后取均值；不除以特征维） |
| `L_commit = Σ_l ||r_{l-1}-sg[e^(l)]||_2^2`, `β_commit=0.25` | `hidvae.commitment_loss`，码字 detach |
| RQ 码本学习 | `hidvae.codebook_loss = Σ_l ||sg[r_{l-1}]-e^(l)||^2`，冻结基线 `RQLayer` 的标准量化项；论文附录只写 encoder commitment，但码本必须可学，作为显式适配记录 |
| `L_align^(l)` 余弦 InfoNCE, `τ=0.07` | `hidvae.tag_alignment_loss` + 每层 `TagProjector` |
| `L_pred^(l)` Focal Loss, `γ=2.0` | `hidvae.focal_loss`（alpha=1），每层 `TagClassifier` |
| `L_unique = mean max(0, cos(z0_i,z0_j)-m)`, `m=0.9`, `β_unique=2.0` | `hidvae.uniqueness_loss`；碰撞对由 detach 的三码构造，`|P|=0` 返回图连通零 |
| `L = L_recon + β_commit L_commit + β_sup Σ(L_align+L_pred) + β_unique L_unique` | `hidvae.total_loss` + `codebook_loss`；`β_sup=1.0` |

## 离线层级标签适配

`results/stage0_build_parquet_2018/items.parquet` 的 `categories` 为空，因此：

- 仅用 `stage1_GeneEmbedding/output_2018/sentence_t5.npy` 的 9,922×768 商品内容向量；
- 嵌套 K-Means：32 个粗类 → 每类 4 个子类（128）→ 每类再 4 个（512），`random_state=42`、`n_init=10`、sklearn 1.6.1；
- 每层标签嵌入 `t^(l)` 取该类成员内容向量的质心；
- 不读取任何交互、valid 或 test 行；缓存 `hierarchical_tags.npz`（sha256 记入 `train_start` 与证据）；
- 论文使用 LLM 生成的标签文本嵌入；本数据集无标签文本，质心是确定性离线替代，已在 alignment `adaptation` 记录。

## 冻结协议

`EPOCHS=1000`、`BATCH_SIZE_PER_RANK=4096`、`LR=1e-3`、`WEIGHT_DECAY=1e-4`、AdamW、`SEED=42`、`CODEBOOK_NUM=3`、`CODEBOOK_SIZE=(256,256,256)`、`CODEBOOK_DIM=32`、`BETA=0.25`。无 CLI/环境变量覆写；单卡分支由 `GENREC_SINGLE_GPU=1` 声明。

论文 Stage 1 使用 batch 128 / LR 3e-4；本 Issue 按冻结项目协议 4096 / 1e-3 执行，偏差记录在证据的 `adaptation`。

## 验收

- 单元测试 `tests/test_hidvae.py`：14 passed（recon、commit、codebook、align τ=0.07、focal γ=2、unique 构造/零退化/梯度、总损失权重、真实 RQ 路径梯度、层级标签嵌套/确定性/缓存、SID 导出与重载）。
- 1-epoch 真实入口冒烟：`results/research/issue811/smoke/`，损失有限、SID 导出、重载 `differing_items=0`。
- 对齐证据：`results/research/issue354/mechanism_evidence/TIGER_2018_hidvae_rq/alignment/<commit>__noconfig__issue811.json`，verdict `ALIGNED`。
- `audit_ten.py` 显示 HiD-VAE `ALIGNED`。

**不启动** 1000-epoch 正式 Stage2 或 Stage3；正式实跑需另行授权。
