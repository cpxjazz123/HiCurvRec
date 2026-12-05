# Issue #692 — QuaSID 保持重建与量化的逐商品梯度权重

## 结论

`ALIGNED`。冻结单卡 Stage2 入口现在按每块实际商品数给 criterion 加权：块均值乘以 `b`、除以本次更新参与重建与量化的总商品数 `N_total`。旧实现统一除以 `n_chunks`；当末尾块较短时，短块里的每个商品会得到 `1/(b·n_chunks)`，而不是 `1/N_total`。修复只改跨块梯度计权；数据顺序、每 epoch 一次优化步、学习率、剪裁、码本、Swing/双塔/HaMR 的采样与系数均不变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq` |
| 修复提交 | `e12f05b664203180860a9cc8174066dcb64280c8` |
| 基提交 | `3c9a3a941fb4f0b5f610a8538ea24745e328a97f` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `325c5beef7e88069d77f985a1473198ff3e1359a5a32f88f65e206ed1f82021e` |
| 参考 | arXiv:2603.00632v1 §4.1 式 (5a)–(5b)、§4.3 式 (14)；`reprodce_data/md/03_QuaSID.md` |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/e12f05b66420__00ed04f4b50e__issue692.json` |

## 偏差与修复

- 旧式：每个块的 criterion 已是商品均值，代码再乘 `1/n_chunks`。2+1 分块时三个商品的权重为 `1/4, 1/4, 1/2`；1+2 时为 `1/2, 1/4, 1/4`。
- 论文式 (5a)–(5b)/(14) 按商品数归一；本次更新应让每个商品获得 `1/N_total`。因此每块贡献 `loss_chunk * (b_chunk / N_total)`。
- 修复抽出真实入口使用的 `accumulate_rqvae_chunks`：`total_items = len(train_sampler)`（多卡 sampler）或 `len(train_dataset)`（单卡），循环内用 `batch.size(0) / total_items` 反传。均匀分块时与旧 `1/n_chunks` 完全一致。
- QuaSID 双塔/HaMR 仍在块循环之后只反传一次；协同项不进入该分母，也不改变采样频率或系数。仅 `train_rqvae.py` 的累积路径与新增测试变更。

## 对齐行为

`results/research/issue692/alignment_check.py` 用真实 `accumulate_rqvae_chunks`、真实 `CRITERION` 和小型 RQVAE 执行；参考为同一模型/数据/码本的单批等权梯度。

| 行为 | 新路径 | 旧路径 | 结果 |
|---|---|---|---|
| 2+1 分块（商品权重 1/3,1/3,1/3） | 对单批参考最大梯度误差 **1.19e−7** | 对参考误差 **>1e−6** | 旧路径对分块敏感；新路径一致 |
| 1+2 分块 | **2.98e−8** | **>1e−6** | 同上 |
| 均匀 1+1+1 | **1.19e−7** | **1.19e−7** | 与旧结果一致，未改变既有行为 |
| 重建 + 式 (5b) 量化 + 总值（1+2 加权重组） | 最大误差 **1.59e−7** | — | 分项与单批一致 |
| `train_rqvae.main` 耦合 | helper 调用 1 次、QuaSID backward 1 次且在其后 | 旧 `loss/n_chunks` 已消失 | 采样频率/系数未变 |
| 参数覆盖 | encoder / decoder / 码本所有收到梯度的参数均在 | — | 集合与参考一致 |

所有梯度对照均在剪裁前；容差 1e−6。

## 回归与边界

- 新增 `tests/test_chunk_weighting.py`：修复前 4 个用例均因 helper 缺失失败；修复后 4/4。
- 全树 `pytest tests -q`：**46 passed**。`#691` HaMR 归约、`#690` 权重、`#689` 边际、`#688` 硬码、`#687` 式 (5b)、`#686` Swing、`#657` 双塔/CVPM 全部保持。
- 相对基提交 `3c9a3a94` 只有 `train_rqvae.py` 与新增 `tests/test_chunk_weighting.py` 变更。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` → `ALIGNED (10/10)`；QuaSID 当前候选 `ALIGNED`，证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字仍绑定修复前源码，只作实验记录，不改变对齐判定。
