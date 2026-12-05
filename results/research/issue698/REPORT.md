# Issue #698 — Guided SID 零前向码本边保持 decoder 输入逐位不变

## 结论

`ALIGNED`。Issue #697 的细层直接重建边最初写成 `quantized_x + codebook_direct - codebook_direct.detach()`，由左至右计算：先把较大的细层部分和加到硬向量和上并舍入，再减掉它，因而“零前向”在 float32 下不成立。修复先计算 `codebook_direct - codebook_direct.detach()` 再相加，使其前向严格为零。真实 float32 反例中三层硬选码字在一个坐标上为 `-1, +1, 2^-25`：硬和为 `2^-25`，细层部分和舍入为 `1`，旧式返回 `0`；修复后梯度开启与关闭的 decoder 输入、独立硬和三者逐位一致。细层直接梯度（#697）、前向硬码、属性首码、残差、encoder/decoder 梯度、其余 STE/停止梯度、评估/导出 SID 均保持。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 修复提交 | `24f01316dca2713a4933f73f138de3c683e756b8` |
| 基提交 | `72c13cc37a082aeb4a6f10b6be15305354069609` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `9c07a00acb03f38d4dcfa528ddccdd4dbc7b63fe765a94a16d0506982410defd` |
| 参考 | arXiv:2609.22227v1 §3.1–3.2 与 Figure 1：选中码字求和进入 decoder；直接码本边必须前向中性且局部为零 |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/24f01316dca2__00ed04f4b50e__issue698.json` |

## 偏差与修复

- 旧式：`quantized_x = quantized_x + codebook_direct - codebook_direct.detach()` 等价于 `(quantized_x + direct) - direct`。当 `quantized_x` 很小时，先加 `direct` 发生舍入，再减 `direct` 会把硬和抵消。
- 反例：同一坐标三层硬选向量 `-1, +1, 2^-25`。三层依次相加得 `2^-25`；自由层独立和 `1 + 2^-25` 在 float32 舍入为 `1`；旧式 `fl(fl(2^-25 + 1) - 1) = 0`，而 no-grad 路径直接返回 `2^-25`。

| 阶段 | decoder 输入（active 坐标） |
|---|---|
| no-grad 硬和 | `2^-25` |
| 旧式 grad 路径 | `0` |
| 修复后 grad 路径 | `2^-25` |

- 修复：先把零前向项算成 `codebook_direct - codebook_direct.detach()`，再与 `quantized_x` 相加。差值对有限同值张量严格为零，因此硬和逐位保持；反向仍只给每层选中码行一次直接梯度。

## 对齐行为

`results/research/issue698/alignment_check.py` 使用真实 `RQVAE.forward`、注册表 criterion 和 identity decoder，使 decoder 输入可直接按位观察；#697 的重复索引样本继续作为直接梯度对照。

| 行为 | 结果 |
|---|---|
| 反例的 grad/no-grad/独立硬和 | 三者逐位相同；active 坐标保持 `2^-25`；重建分项误差 **0** |
| #697 三层选中行直接边 | 每层误差 **0**；前向/损失值误差 **0**；未选行零；重复索引累加 |
| encoder/decoder 梯度 | 与修复前 STE 路径误差 **0**；参数集合一致 |
| 硬码 / 强制首码 / 导出 | train=eval=forward=export；首 token 精确等于强制桶 |
| 候选树全量测试 | **16 passed**（含 #696/#697、前向位测试、trie-merge、桶初始化、重载与导出） |
| 隔离 diff | 仅 `model/layers.py` 与新增 `tests/test_codebook_edge_forward.py` |

生产 dtype 为 float32；梯度容差沿用 Issue 的 1e−6，实测误差为 0；前向位比较使用 `torch.equal`，不是数值容差。

## 回归与边界

- 新增 `tests/test_codebook_edge_forward.py`：修复前红（grad 路径 `0` vs 硬和 `2^-25`），修复后 1/1；全树 16/16。
- 修复只改 decoder 输入的零前向项计算顺序；残差链、硬码、直接梯度接法与所有损失不变。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应为 `ALIGNED (10/10)`；Guided 当前证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字绑定旧源码，只作 `experiment_records`。
