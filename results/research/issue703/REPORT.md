# Issue #703 — Guided SID 细层平方欧氏距离消除消减误选

## 结论

`ALIGNED`。普通 VQ 自由层原先用 `||r||² - 2r·c + ||c||²` 的展开式计算平方欧氏距离；float32 下大公共项舍入会制造假并列。真实反例：残差 `r=(1,0)`、`c0=(1,2^-13)`、`c1=(1,0)`，旧距离为 `[0,0,...]`，硬 argmin 选靠前的 `c0`；逐坐标平方差参考为 `[2^-26,0,...]`，应选 `c1`。修复改为直接逐坐标相减、平方、求和；硬 argmin、真实并列的首索引规则、强制首码、逐商品独立性、距离类型与训练配置均未改变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 修复提交 | `bba98ac72c778ee521ca41fbd11ecef90e5cc0e3` |
| 基提交 | `b2670a28f2f86a014b0fdc4af2b5279799add841` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `e55a7b75cf30b9951bd77a6312c9fe99bc24265211d2a040fa25cb5945f5ea51` |
| 参考 | arXiv:2609.22227v1 §3.1–3.2 式 (1)：自由层按逐商品残差的平方欧氏距离硬 argmin |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/bba98ac72c77__00ed04f4b50e__issue703.json` |

## 偏差与修复

- 旧实现：`latent.pow(2).sum(1) - 2 latent @ codebook.t() + codebook.pow(2).sum(1).t()`。
- 反例中两个点积均精确为 1；`||c0||²=1+2^-26` 在 float32 舍入为 1，故旧距离 `[0,0]`，首索引规则误选 `c0`。
- 修复：`(latent[:, None, :] - codebook[None, :, :]).pow(2).sum(dim=-1)`；注册表描述同步。没有加容差平局、没有改全局精度、没有改距离类型或训练配置。

| 距离 | c0 | c1 | 硬索引 |
|---|---|---|---|
| 旧展开式 | 0 | 0 | 0（误选） |
| 直接平方差 | `2^-26` | 0 | 1（正确） |

## 对齐行为

| 行为 | 结果 |
|---|---|
| 真实 RQVAE 反例 | 新距离 `[2^-26,0,...]` 与直接参考逐位一致；SID、导出、decoder 输入与参考一致 |
| 码字交换 | 交换 `c0/c1` 后硬索引随位置正确变化 |
| 真实并列 | 两条相同码字时仍取首索引 0；直接距离逐位一致 |
| 普通非边界样本 | 64 个随机 32 维 latent × 256 随机码字，距离误差 **0**，argmin 一致 |
| 两个自由层 | 随机 RQVAE 的 forward 与 export 在两层均与直接参考索引一致 |
| 初始化最近邻残差 | `init_codebook` 返回残差与直接 argmin 参考误差 **0** |
| 导出 / 重载 | 同权重重新加载完整 SID 与首列逐位一致；强制首码保持 |
| 候选树全量测试 | **25 passed** |
| 隔离 diff | 仅 `distances/__init__.py`、`distances/distance.py` 与新增测试 |

硬前向用 `torch.equal` 精确比较；梯度回归沿用 1e−6。

## 回归与边界

- 新增 `tests/test_distance_exactness.py`：修复前 3 failed；修复后 3/3；全树 25/25。
- #696–#702 的逐商品损失/计权、三层硬查表、STE 与停止梯度、直接重建边、逐商品属性首码、训练子集映射、trie/桶初始化、重载/导出全部保持。
- 9,922 个商品的属性首码与冻结 NPZ 未被修改；距离改动只影响自由层硬选码排序。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 应为 `ALIGNED (10/10)`；Guided 当前证据即上表 JSON。
- 按 Issue 要求，未运行完整 Stage2/Stage3；既有实验数字绑定旧源码，只作 `experiment_records`。
