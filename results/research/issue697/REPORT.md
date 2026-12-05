# Issue #697 — Guided SID 细层选中码向量接收直接重建梯度

## 结论

`ALIGNED`。修复前，自由层的 STE 返回 `x + (x_q - x).detach()`，对选中码向量的直接导数为零；解码器只接收该返回值，因此单独反传重建项时，第 1、2 层码本梯度为 `None`（第 0 层因属性桶强制路径已由 #481/#696 具备直接边）。修复后，在真实 `RQVAE.forward(first_codes=...)` 与注册表 criterion 中，三层选中码行均收到与“固定硬索引收集码向量并直接求和”参考完全一致的重建梯度；重复索引按出现次数累加，未选行保持零。新增边为零前向、且在残差链之外，只补足直接重建边一次；前向硬码、属性首码、逐层残差、encoder/decoder 梯度、承诺/码本损失与停止梯度关系、评估/导出 SID 均未改变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 修复提交 | `72c13cc37a082aeb4a6f10b6be15305354069609` |
| 基提交 | `0d200216dacfb26e19784a3da4d17146ef1d3b0e` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `7170797869cffed7beef61b9234a1a3d3532b040e25fa03f14477dc12cab0af6` |
| 参考 | arXiv:2609.22227v1 §3.1–3.2 与 Figure 1：选中码字求和进入 decoder，逐商品平方 L2 驱动训练，重建梯度经 STE 到达码本 |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/72c13cc37a08__00ed04f4b50e__issue697.json` |

## 偏差与修复

- 自由层 `VQLayer.forward` 使用 `x + (x_q - x).detach()`：前向是硬选码字，反向只把梯度传给 encoder，选中码向量被 detach，重建梯度不到码本。
- 第 0 层强制属性码按 #481/#696 直接把码向量送入 decoder，因此已有直接重建梯度；本 Issue 只补自由层。
- 修复：`RQLayer.forward` 收集非强制层实际硬选中的码向量，之和记为 `codebook_direct`，在返回 decoder 输入时加入 `codebook_direct - codebook_direct.detach()`。该项前向恒为零，反向只对选中码行贡献一次上游梯度；它不进入残差链，因此不会使同一码字经后续残差再次获得重建梯度。强制层不重复添加。其他损失、系数、权重、前向值与导出路径不变。

## 对齐行为

`results/research/issue697/alignment_check.py` 使用真实 `RQVAE.forward`、注册表 criterion 与固定硬索引参考；batch 含两行重复输入，覆盖重复索引累加。

| 行为 | 结果 |
|---|---|
| 三层选中行直接重建边 | 每层误差 **0**；前向/损失值误差 **0**；未选行零；重复首码累加 |
| encoder/decoder 梯度 | 与修复前 STE 路径（码向量 detach）误差 **0**；8 个参数集合一致 |
| 硬码 / 强制首码 / 导出 | train=eval=forward=export；首 token 精确等于强制桶 |
| 候选树全量测试 | **15 passed**（含 #696 逐商品平方 L2、trie-merge、桶映射/初始化、强制首码、重载与导出） |
| 隔离 diff | 仅 `model/layers.py` 与新增 `tests/test_fine_codebook_reconstruction.py` |

生产 dtype 为 float32；容差沿用 Issue 的 1e−6，实测误差为 0。

## 回归与边界

- 新增测试修复前红：细层梯度为 `None`；修复后 2/2。全树 15/15。
- 独立核对只限定选中码向量的直接边，不假定论文未给出的完整 STE Jacobian；encoder 仍只走原有残差/STE 路径。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应仍为 `ALIGNED (10/10)`；Guided 当前证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字绑定修复前源码，只作 `experiment_records`，不改变对齐判定。
