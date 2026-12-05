# Issue #701 — Guided SID 细层 STE 前向保留硬查表码字

## 结论

`ALIGNED`。自由层旧 STE 写作 `x + (x_q - x).detach()`；`.detach()` 只影响反向，前向仍按 `x + (x_q - x)` 计算，float32 下差值先舍入再加回，可能不等于查表值。真实反例：`x=1`、选中码字 `x_q=2^-26`，差值 `fl(2^-26 - 1)` 舍入为 `-1`，旧式前向返回 `0`，而硬查表为 `2^-26`。修复改用自定义 straight-through：前向直接返回硬查表码字，反向对 latent 保持恒等边、对码向量停止梯度；仅普通 VQ 的自由层使用，EMA/SimVQ 路径不变。真实 RQVAE 的 train/eval/no-grad/export 与独立硬选码参考逐位一致。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 修复提交 | `b2670a28f2f86a014b0fdc4af2b5279799add841`（代码 `2951a182`） |
| 基提交 | `5fb9f6cc8963add99062c784c565cc15f453931b` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `c428c63382c25b26c79bfc6d3284bfe7b1d17411deccbc19cd276ea25f7ea3f5` |
| 参考 | arXiv:2609.22227v1 §3.1–3.2 与 Figure 1：自由层平方欧氏硬选码、残差减真实码字、decoder 输入为逐层码字和；STE 只规定反向接法 |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/b2670a28f2f8__00ed04f4b50e__issue701.json` |

## 偏差与修复

- 旧式：`x_q = x + (x_q - x).detach()`；前向不是恒等查表。反例中旧式自由层输出 `0`，硬查表 `2^-26`；该值进入逐层残差与 decoder 硬和，且 no-grad 路径同样执行，故仅比较 train/eval/export 一致性无法发现。
- 修复：新增 `torch.autograd.Function` 的 `_HardStraightThrough`：
  - forward 返回硬查表码字本身，不做 `x + (x_q - x)` 舍入；
  - backward 对码向量返回 `None`（停止梯度），对 latent 返回上游梯度（恒等边）。
- 仅在 `type(self) is VQLayer` 的自由层调用；强制首层仍直连，EMA/SimVQ 使用各自现有路径。选码、量化分项、残差梯度关系、配置和损失系数不变。

## 对齐行为

`results/research/issue701/alignment_check.py` 使用真实 RQVAE、独立逐层硬选码/查表/残差求和参考，以及手工 STE 梯度参考。

| 行为 | 结果 |
|---|---|
| 反例前向（train/eval/no-grad/export） | 硬索引、逐层查表值与 decoder 输入逐位一致；逐层值 `[0, 2^-26, 0]`；active 和 `2^-26` |
| 局部 STE Jacobian | 上游 2.0 → encoder 恒等 2.0；码向量停止；commitment 只动 encoder；codebook 只动选中码行 |
| 真实重建梯度 | 与手工 STE 参考的损失值、全部参数梯度、三层码本选中行误差均 **0**；未选行零；8 个 encoder/decoder 参数覆盖 |
| 候选树全量测试 | **22 passed**（#696–#699、新 STE 用例、trie-merge、桶初始化、重载/导出） |
| 隔离 diff | 仅 `model/layers.py` 与新增 `tests/test_ste_forward_value.py` |

生产 dtype 为 float32；硬前向用 `torch.equal` 精确比较，梯度容差 1e−6，实测误差为 0。

## 回归与边界

- 新增 `tests/test_ste_forward_value.py`：修复前红（grad/no-grad 均返回 0 vs 参考 2^-26）；修复后 3/3；全树 22/22。
- #696 逐商品平方 L2、#697 细层直接重建边、#698 零前向位一致、#699 单卡 2+1/1+2 逐商品计权及均匀分块均保持。
- 边界例未出现索引误选；旧路径的偏差是前向值而非硬索引，已单独记录。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应为 `ALIGNED (10/10)`；Guided 当前证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字绑定旧源码，只作 `experiment_records`。
