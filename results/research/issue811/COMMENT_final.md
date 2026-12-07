## #811 完成 — HiD-VAE 实现并对齐（`ALIGNED`，未正式训练）

**对齐判定**：`ALIGNED`。独立 ARM `stage2_RQ-VAE/reproduce/TIGER_2018_hidvae_rq`（自冻结基线 `TIGER_2018_beh_rq` 复制），论文 `arXiv:2508.04618v2` 无可用官方仓库（SOURCES.md 记录 HTTP 410），按 `reprodce_data/md/20_HiD-VAE.md` 逐条实现；`audit_ten.py` 为 **`ALIGNED (20/20)`**。

**机制落地**

- RQ-VAE 主干：三层 256×32 残差量化，`z_q^(l)=Σ_{j≤l}e^(j)`，`L_recon=||x-D(z_q^(L))||²`；保留冻结基线的码本项 `Σ||sg[r]-e||²` 与论文 commitment `Σ||r-sg[e]||²`（`β_commit=0.25`）。
- 层级监督：每层 cosine InfoNCE（`τ=0.07`）对齐 `P_l(t^(l))`；每层 Focal 分类器（`γ=2.0`，隐藏维 `2·d·(l+1)`，dropout 随层增大）预测 `c^(l)`；`β_sup=1.0`。
- 去纠缠：同 batch 内三码全同的不同商品对，在量化前 `z0=E(x)` 上施加 `mean max(0, cos-m)`，`m=0.9`、`β_unique=2.0`；`|P|=0` 返回零且无 NaN，梯度只回传 `z0`。
- 总损失：`L_recon + L_codebook + 0.25·L_commit + 1.0·Σ(L_align+L_pred) + 2.0·L_unique`。

**必要适配（已写入证据 `adaptation`）**

- `items.parquet` 的 `categories` 为空：仅用 `sentence_t5.npy` 内容向量做确定性嵌套 K-Means（32/128/512，seed 42，sklearn 1.6.1），类质心作为标签嵌入；不读取任何交互/valid/test 数据。
- 论文 Stage 1 为 batch 128 / LR 3e-4；按冻结项目协议执行 per-rank 4096 / LR 1e-3，偏差如实记录。
- 论文附录只写 encoder commitment；码本学习保留标准 RQ-VAE 量化项（显式记录）。

**验证**

| 项 | 结果 |
|---|---|
| 机制测试 | **14 passed**（recon、codebook/commit 停止梯度、align τ=0.07、focal γ=2、unique 构造/零退化/梯度、总损失权重、真实 RQ 路径梯度、层级标签嵌套/确定性/缓存、SID 导出与重载） |
| 独立参考检查 | 9/9 通过；`z_q^(l)` 与手算码字和最大误差 1.19e-07 |
| 1-epoch 真实入口 | loss 40.0213（有限），SID 导出 9,922 项 |
| checkpoint 重载 | `differing_items=0` |

**证据与提交**

- `results/research/issue354/mechanism_evidence/TIGER_2018_hidvae_rq/alignment/356d0074ad7c687b5714ee947ae87f4d6f4f3e86__noconfig__issue811.json`（含 `reprodce_data` 文件哈希）
- `results/research/issue811/`（CONTRACT、RUN_LOG、PYTEST.txt、alignment_metrics.json、smoke/）
- commits `356d0074ad`（实现）、`535ddd8f9c`（证据）、`9536ff6f23`（日志），已推送 `main`。

按 Issue #811 约束，**未启动** 1000-epoch 正式 Stage2 或 Stage3。关闭本 Issue。
