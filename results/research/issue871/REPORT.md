# Issue #871 — Guided SID v2 重对齐(per-batch, guided 首层与 Var(Z) 量级审计)

## 身份

| 项 | 值 |
|---|---|
| ARM | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 论文 | `arXiv:2609.22227v1` · `reprodce_data/md/05_GuidedSID.md`(无官方仓库) |
| 候选提交 | `bba98ac72c778ee521ca41fbd11ecef90e5cc0e3` |
| 配置 SHA-256 | `00ed04f4b50e…` |
| 证据(paper path) | `.../TIGER_2018_guided_rq/alignment/bba98ac72c77__00ed04f4b50e__issue871.json` |
| 测试 | **29 passed** |

## 论文核对与适配

| 项 | 论文 | 本树 |
|---|---|---|
| guided 层 | **level 0**(粗层)强制为属性标签,码本行仍可学习 | 相同 |
| 细层 | 普通 residual RQ | level 1–2 普通 argmin |
| K / L | **256 / 6** | **256 / 3**(冻结 SID 契约) |
| 属性 | targeting country(工业广告) | `metadata.attributes.jsonl` 的 category 路径 + 论文 trie-merge(255 bucket + missing);`items.parquet` 的 `categories` 为 null,故为**近似属性** |
| batch / lr / optimizer / scheduler | **未披露** | batch 4096、lr 1e-3、AdamW、wd 1e-4、50-epoch warmup + linear、clip 1.0 |
| 更新 | — | **per-batch**,3 步/epoch;`total_steps = 1000 × 3`,`warmup_steps = 50 × 3` |

`L=6→3`、属性代理、未披露的通用超参均写入 `information_loss`。

## 1-epoch 量级审计(真实入口,3 步)

| 项 | 值 |
|---|---|
| reconstruction / quantization | **0.386456** / **3.01261e-5** |
| 梯度占比(encoder.rq.decoder) | reconstruction **1.0000** / quantization **4.73e-5** |
| guided 索引匹配 | **true**(所有 batch) |
| guided 码本重建梯度 | **0.018190**(可学习,非冻结) |
| collision | **0.048377**(9,442/9,922) |
| post active / `K_eff` | 256/256/256;12.038 / 11.490 / 4.234 |
| `σ²` | 5.2332e-5(`Var(Z)`) |

## 100-epoch 短程哨兵(生产 schedule)

| 项 | 值 |
|---|---|
| collision | **0.784822**(2,135/9,922) |
| active codes | **256 / 8 / 10** |
| perplexity | 162.949 / 4.697 / 5.492 |
| `O_π` | 0.96594 / 0.95015 / 0.95898 |
| `K_eff` | **1.0353 / 1.0525 / 1.0428**(全部 ≤1.1) |
| `σ²` | 0.891618(`Var(Z)`) |
| 终态 loss / quant / lr | 1.16069 / 1.05903 / 0 |
| 重载 | `differing_items=0`,guided 索引匹配 true |
| 墙钟 | 21.1 s |

**退化**:1 epoch 时三层仍满 256 码、collision 0.048;到 5 epoch 时细层已降到 52/74 码,10 epoch 时 4/6 码,quantization loss 从 3e-5 升到 ~1.0。100 epoch 时细层仅 8/10 码、collision 0.785、`K_eff≈1.04`,审计按 v2 规则输出 collision 与 `K_eff` 双重退化 warning。不启动正式 Stage2/Stage3(本 Issue 也明确禁止)。

## 判定

- 机制对齐:**ALIGNED**(paper path,9/9);guided 层强制索引、码本可学习、细层自由 residual、`σ²=Var(Z)`、per-batch 3/3、checkpoint 重载 0。
- 训练动力学:per-batch + 框架 lr 1e-3 下细层码本塌缩;按 v2 记录为退化风险,不据此改机制或调参。
- 全仓审计 **21/21 ALIGNED**;未重跑、未换种子。
