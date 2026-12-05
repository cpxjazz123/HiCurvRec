# Issue #696 — Guided SID 重建按逐商品平方 L2 计算

## 结论

`ALIGNED`。Guided SID 的重建项现在按论文 §3.1/§3.2 与 Figure 1 的 $\lVert z-\hat z\rVert^2$，先对每个商品的输入坐标求平方差之和，再对批内商品求平均。旧实现 `F.mse_loss` 同时平均商品与坐标，使同一非零重建误差下的重建分项及其直接 encoder/decoder 梯度只有参考的 `1/D`（D 为嵌入宽度）；强制首层属性桶的选中码本行也因此只收到 `1/D` 的重建梯度。修复后，强制首码的选中行 0/1/2 收到与独立参考一致的重建梯度，未使用的第 3 行保持零梯度。trie-merge、桶映射/初始化、强制首码、细层最近邻与残差、承诺/码本停止梯度、checkpoint 重载与 SID 导出均未改变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 修复提交 | `0d200216dacfb26e19784a3da4d17146ef1d3b0e` |
| 基提交 | `b2b2c429854ff05983558906a95575656bc8afe7` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `5b0f970d1ab781e4f624a698f4307159adcde7927d3d25296f048ca1b5c26c93` |
| 参考 | arXiv:2609.22227v1 §3.1/§3.2 与 Figure 1；强制首层码本行仍经 STE 接收重建梯度 |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/0d200216dacf__00ed04f4b50e__issue696.json` |

## 偏差与修复

- 旧式：`F.mse_loss(reconstructed, target)` 对商品和 D 个输入坐标同时平均；等价于逐商品坐标平方和的 `1/D`。
- 论文：逐商品重建项为 $\lVert z-\hat z\rVert^2$；重建分项先按商品计算，再对批内平均。
- 修复：`losses/reconstruction.py` 改为逐商品 `(reconstructed - target)^2` 展平后对坐标求和、再对商品平均；`SPEC["form"]` 改为 `per_item_squared_l2`，注册表描述同步。其余损失、系数、前向、强制首码与导出路径不变。
- 强制首码路径：`RQVAE.forward(..., first_codes=...)` 仍把属性桶索引强制写入第 0 级 token；选中的第 0 级码本行通过 STE 接收修复后的重建梯度，未选中的行不接收梯度。

## 对齐行为

`results/research/issue696/alignment_check.py` 使用真实 `RQVAE.forward(first_codes=...)` 与注册表构建的训练 criterion；参考为显式逐商品坐标平方和。

| 行为 | 结果 |
|---|---|
| 2 维 / 7 维 float64 值 | 对参考误差 **4.44e−16**；旧 MSE 正好为参考的 1/2 与 1/7 |
| 5×7 直接输入梯度 | 对参考误差 **0**；旧 MSE 梯度 = 参考 / 7 |
| 真实 RQVAE + 强制首码 + criterion | 重建分项误差 **0**；旧 MSE×8 与参考一致；量化分项逐位相同；首 token 等于强制桶 |
| 强制首码与 encoder/decoder 梯度 | 参数集合一致，最大误差 **0**；选中行 0/1/2 非零、未使用行 3 为零；8 个 encoder/decoder 参数参与 |
| 硬码 / 残差 / 导出 | train/eval/`get_indices`/forward SID 逐位一致；首 token 保持强制值 |
| 注册表 | `LOSSES["reconstruction"]["spec"]["form"] == "per_item_squared_l2"` |

生产 dtype 为 float32；高精度解析对照使用 float64。容差沿用 Issue 的 1e−6；实际误差远低于该界。

## 回归与边界

- 新增 `tests/test_reconstruction_l2.py`：修复前 3 failed；修复后 3/3。
- 候选树全量测试（从仓库根运行）：**13 passed**。trie-merge、桶预算/覆盖、桶均值初始化、强制首码、细层码、checkpoint 重载与导出全部保持。
- 相对基提交 `b2b2c429` 只有 `losses/__init__.py`、`losses/reconstruction.py` 与新增测试三个文件变更。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应为 `ALIGNED (10/10)`；本报告记录运行结果。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字仍绑定修复前源码，只作实验记录，不改变对齐判定。
