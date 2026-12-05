# Issue #702 — Guided SID 真实入口逐商品属性首码核验

## 结论

`ALIGNED`，**无需修改候选源码**。独立构建的 §3.3 全路径频数 trie 参考与训练器实际读取的 `guided_sid_buckets.npz` 在全部 9,922 个冻结商品 ID 上逐项相等：整数首码差异 **0**，255 个非空桶的成员集合、代表路径与训练频数全部一致，保留码 0 覆盖 517 个缺失/未知商品。训练子集 9,892 个 ID 的 `first_codes` 与参考完全一致；最新 Guided checkpoint 的真实 `get_indices` 导出、`_extend_collisions` 扩展 SID 首列及同权重重新加载模型的完整 SID 均与加载表逐位一致。行序交换反例证明检查能发现“按 JSONL 行序而不是 `item` 字段连接”的错位。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq` |
| 候选提交 | `b2670a28f2f86a014b0fdc4af2b5279799add841` |
| 核查时 main | `79c6919da658891b6ad624f96a69cd0a76d5417e` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `c428c63382c25b26c79bfc6d3284bfe7b1d17411deccbc19cd276ea25f7ea3f5` |
| 属性输入 SHA-256 | `00fe09973ffe12e787566050a2fdad2dc8ef0fc6dc257e0d2ef09ae9ce6fd67d` |
| 训练输入 SHA-256 | `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790` |
| 实际加载表 SHA-256 | `8afbcf7b736c87c65461ae68b95e41b42bf94420cf8d9e7127b71f8b20761f53` |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_guided_rq/alignment/b2670a28f2f8__00ed04f4b50e__issue702.json` |

## 独立参考

`results/research/issue702/alignment_check.py` 不使用候选构建器输出作为预期：

1. 按 JSONL 的 `item` 字段显式连接 9,922 条属性记录；分隔段做 HTML 实体解码与 `strip`。
2. 以训练侧唯一 `target` 商品统计完整路径频数（9,892 个 ID；空路径不计）。
3. 自建同父合并：完整路径为节点；有后代的终止类目挂自身节点，纯叶挂父节点；保留 0；非空预算 255；每次选全局最低子频的兄弟组，合并其两个最低频桶，合并桶留在父位置；整棵子树折叠后上移；固定路径字典序并列。
4. 最终桶按 `(path, 最小成员)` 编号；训练到桶的成员映射；未见非空路径按最长共享前缀聚合训练频数回退。

## 逐项结果

| 行为 | 结果 |
|---|---|
| 全量 9,922 商品整数首码 | 差异 **0**；首例差异 `None` |
| 255 个非空桶成员集合 | 完全一致 |
| 255 个代表路径 / 训练频数 | 完全一致 |
| 非空 / 保留桶 | 9,405 / 517；桶值 0..255 |
| 训练子集（9,892 ID）`first_codes` | 差异 **0** |
| 行序交换反例 | 行序实现 i:0 从 0 变 1；显式 `item` 连接不变 |
| 真实导出（全部 9,922 embedding） | 首列与加载表逐位一致 |
| `_extend_collisions` 扩展 SID 首列 | 逐位一致 |
| 同权重重新加载 | 完整 SID 与首列逐位一致 |

真实导出使用最新 Guided Stage2 checkpoint：`results/stage2_RQ-VAE/_runs/stage2_004e198c0a4c4269a49c0ee577a99bea/TIGER_2018_guided_rq/result/rqvae_best.pth`。无可用的“当前表 + 新代码”完整训练导出时，本轮只做无优化 `get_indices`/重载检查，未启动完整 Stage2。

## 回归与边界

- 未修改候选树；相对 `b2670a28` 的候选 diff 为空。修复触发条件（错位、错误桶语义、错误生效路径）均未出现。
- 现有 Guided 测试 **22/22**：#696–#701 的逐商品损失/计权、三层硬查表、STE 与码本停止梯度、直接重建边、trie/桶初始化、重载/导出全部保持。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` 为 `ALIGNED (10/10)`；Guided 当前证据即上表 JSON。
- 按 Issue 要求，未运行完整 Stage2/Stage3；既有实验数字绑定旧源码，只作 `experiment_records`。
