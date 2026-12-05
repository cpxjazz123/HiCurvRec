# Issue #699 — Guided Stage2 跨块累积保持逐商品梯度权重

## 结论

`ALIGNED`。冻结单卡入口原先对每块已按商品平均的 criterion 统一除以块数：块大小为 `b`、块数为 `n` 时，每块内商品系数为 `1/(b n)`。真实末块短于 4096 时，同一次更新的损失与梯度会随分块位置改变。修复按每块实际商品数 `b` 与本次更新总商品数 `N` 的比值加权（`b/N`），每个商品系数恒为 `1/N`；重建/量化日志均值与首码重建梯度诊断使用同一系数。2+1、1+2 与均匀分块均与独立单批逐商品均值一致；均匀分块保持旧结果。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 修复提交 | `5fb9f6cc8963add99062c784c565cc15f453931b` |
| 基提交 | `24f01316dca2713a4933f73f138de3c683e756b8` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `b2e10d83aef9d784bb5fc1d536bfeb18c3dad5f9a9e016c0bc485f61f75d71e4` |
| 参考 | arXiv:2609.22227v1 §3.1–3.2 与 Figure 1：逐商品平方 L2 重建与量化目标；同一次优化更新内每个商品等权 |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/5fb9f6cc8963__00ed04f4b50e__issue699.json` |

## 偏差与修复

- 旧式：`(loss / n_chunks).backward()`；2+1 时商品系数为 `1/4, 1/4, 1/2`，1+2 时为 `1/2, 1/4, 1/4`，独立单批参考均为 `1/3`。
- 修复：新增 `accumulate_rqvae_chunks(model, loader, criterion, device, total_items, epoch)`，按 `weight = b/N` 反传 `loss * weight`；`total_items` 单卡取 `len(train_dataset)`，分布式取 `len(train_sampler)`。首码重建诊断对 `recon_loss * weight` 求梯度并累加，报告总梯度范数；日志的 loss/recon/quant 用同一 `b/N` 权重归约。
- 保留数据顺序、每 epoch 一次优化步、梯度裁剪、调度、多卡 DDP 契约与现有损失系数。修复只触及 `train_rqvae.py` 累积入口与新增测试。

## 对齐行为

`results/research/issue699/alignment_check.py` 使用真实 `accumulate_rqvae_chunks`、真实 criterion 与固定输入/首码/权重/码本；参考为同 3 个商品单批逐商品均值。

| 分块 | 新梯度误差 | 旧梯度误差 | 损失/重建/量化值误差 | 首码诊断 |
|---|---|---|---|---|
| 2+1 | **2.98e−8** | **0.5146** | 3.18e−7 / 1.59e−7 / 9.93e−9 | **0** |
| 1+2 | **5.96e−8** | **0.5064** | 3.97e−7 / 2.38e−7 / 9.93e−9 | **0** |
| 1+1+1 | **2.98e−8** | 2.98e−8（不变） | 3.18e−7 / 2.38e−7 / 9.93e−9 | **0** |

三层码本选中行误差 ≤3e−8；未选行在参考与候选中均为零。encoder/decoder 与全部参数集合一致。

## 回归与边界

- 新增 `tests/test_chunk_weighting.py`：修复前因 helper 缺失为红；修复后 3/3；全树 **19/19**。
- #696 重建平方 L2、#697 细层直接重建边、#698 零前向位一致、trie-merge、桶映射/初始化、强制首码、checkpoint 重载与 SID 导出全部保持。
- 隔离 diff：仅 `train_rqvae.py` 与新增 `tests/test_chunk_weighting.py`。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应为 `ALIGNED (10/10)`；Guided 当前证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字绑定旧源码，只作 `experiment_records`。
