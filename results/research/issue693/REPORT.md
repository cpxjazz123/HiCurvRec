# Issue #693 — QuaSID 按式 (5a) 计算逐商品重建平方 L2

## 结论

`ALIGNED`。重建项现在按式 (5a) 先对每个商品的输入坐标求平方差之和，再对批内商品求平均。旧实现 `F.mse_loss` 同时平均商品与坐标，因此同一非零重建误差下，旧重建分项及其直接 encoder/decoder 梯度是参考的 `1/D`（D 为嵌入宽度）；修复后与独立逐商品平方 L2 参考一致。解码前向、残差/STE、硬码、跨块计权、量化、双塔与 HaMR 均未改变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq` |
| 修复提交 | `14b8b754df2e4a06310f34b7f3a167261367b016` |
| 基提交 | `e12f05b664203180860a9cc8174066dcb64280c8` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `a0da6d961421d10332c2e056b16265bc8e154672d439b570938db3574d641253` |
| 参考 | arXiv:2603.00632v1 §4.1 式 (5a)、附录 A.2；锁定底座 RQ-VAE-Recommender `ReconstructionLoss.forward` 按坐标求和、入口按商品平均 |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/14b8b754df2e__00ed04f4b50e__issue693.json` |

## 偏差与修复

- 旧式：`F.mse_loss(reconstructed, target)` = 对商品和 D 个坐标同时平均；等价于逐商品坐标平方和参考的 `1/D`。
- 式 (5a)：`1/|B| Σ_i ℓ_rec(x_hat_i, x_i)`，`ℓ_rec` 为逐商品 L2；锁定底座实现为坐标平方差之和再对商品平均。
- 修复：`reconstruction_loss` 改为逐商品 `(reconstructed - target)^2` 展平后按坐标求和，再对商品平均；`SPEC["form"]` 与注册表描述同步为 `per_item_squared_l2`。其余损失、系数、前向与导出路径不变。

## 对齐行为

`results/research/issue693/alignment_check.py` 使用真实 `RQVAE.forward` 与注册表构建的训练 criterion；参考为显式逐商品坐标平方和。

| 行为 | 结果 |
|---|---|
| 2 维 / 7 维浮点 64 值 | 对参考误差 **4.44e−16**；旧 MSE 分别正好是参考的 1/2 与 1/7 |
| 5×7 直接输入梯度 | 对参考误差 **0**；旧 MSE 梯度 = 参考 / 7 |
| 真实 RQVAE + criterion（4×8） | 重建分项对参考误差 **4.77e−7**；旧 MSE×8 与参考一致；量化分项与式 (5b) 直接值逐位相同 |
| 真实 encoder/decoder 梯度 | 参数集合一致，最大误差 **0** |
| 硬码 / 残差 / 导出 | train/eval/`get_indices`/forward SID 逐位一致；确定性码本结果保持 |
| 注册表 | `LOSSES["reconstruction"]["spec"]["form"] == "per_item_squared_l2"` |

生产 dtype 为 float32；高精度解析对照使用 float64。容差按 Issue 保持 1e−6；实际误差远低于该界。

## 回归与边界

- 新增 `tests/test_reconstruction_l2.py`：修复前 3 failed；修复后 3/3。
- 全树 `pytest tests -q`：**49 passed**。`#692` 不等长分块、`#691` HaMR 归约、`#690` 权重、`#689` 边际、`#688` 硬码、`#687` 式 (5b)、`#686` Swing、`#657` 双塔/CVPM 全部保持。
- 相对基提交 `e12f05b6` 只有 `losses/reconstruction.py`、`losses/__init__.py` 与新增测试变更。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` → `ALIGNED (10/10)`；QuaSID 当前候选 `ALIGNED`，证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字仍绑定修复前源码，只作实验记录，不改变对齐判定。
