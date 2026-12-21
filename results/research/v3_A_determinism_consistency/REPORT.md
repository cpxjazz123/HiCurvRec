# v3 ↔ 原始 A 确定性一致性交叉实验报告

日期: 2026-12-21
范围: Experiment 1（静态一致性）· Experiment 2（目标/RQ-VAE 交叉交换）· Experiment 3（训练过程分歧追踪）
数据目录: `results/research/v3_A_determinism_consistency/`

## 0. 结论摘要

1. **共享实现一致**：v3 与原始 A 的模型、损失、距离、训练配置 `config/train_config.json`（sha256 `00ed04f4...2930e64`）、优化器、`world_size=4`、`seed=42`、1000 epoch 完全相同；源码差异仅在目标绑定常量、`ARM_NAME`/guard 与测试名。
2. **唯一上游数值差异来自结构监督目标**：
   - 两份 target 的 `item_ids` / `valid` mask / catalog / 训练事件完全相同；`coords` 同 shape `(9922, 32)`、同为 float32，但 293,092 / 317,504 个元素不同（92.3%）。
   - 差异幅度极小：max abs `1.6466e-6`，mean abs `7.03e-8`，行 L2 max `2.7221e-6`；有效行余弦 similarity min `0.9999999999963`、mean `0.99999999999984`；两者均保持单位范数（norm diff max `1.6857e-7`）。
   - 源头：v3 target 在运行时由 `build_target_v3` 重新计算三个 motif 视图并做 500-epoch fusion；A target 加载 `results/research/rq2_multigranularity_geometry/datasets/rq2_dataset_cache.npz` 中预计算视图做 fusion。事件/catalog/valid mask 完全一致，融合实现/初始化代码一致；视图缓存与当前重算之间的浮点差异经 fusion 训练放大为目标坐标差异。
3. **交叉交换（Experiment 2）证明结构目标向量决定全部下游结果**：
   - Stage2：`E2(v3 实现 + A target)` 的 `item_sids.json` 与原始 A (`E4`) **字节哈希完全相同**（`6d469828...69d3c`，9922/9922 商品四级 SID 全等）；`E3(A 实现 + v3 target)` 与原始 v3 (`E1`) **字节哈希完全相同**（`416021b4...7430c`，9922/9922 全等）。
   - Stage3：`E2` 与 `E4` 的 `test_final.json` 指标、`layer_hits`、Stage3 checkpoint SHA-256 (`b1f48747...7f1a0`) 全部逐位一致；说明 **相同 SID + 相同 Stage3 配置 + 相同 T5 确定性流程即可逐位复现结果**。
   - Stage3：`E3` 与 `E1` 的 `test_final.json` 四项指标、`layer_hits`、Stage3 checkpoint SHA-256 (`ca03fb69...f4a7d319`) 也全部逐位一致；`E3` 的 Stage2 SID 与 `E1` 完全一致（9922/9922）。
4. **关键静态发现（T5 配置并非完全由超参数决定）**：v3 与 A 的 `stage3_input_config` 除路径外还有 `vocab_size` / `eos_token_id` 不同：v3 `790/789`，A `789/788`。原因是第四级 collision-extension 码最大值不同（v3 `786`，A `785`）。这意味着 SID 差异会改变 T5 embedding 词表大小，从而改变初始参数和整个 T5 训练轨迹——这是从 structure target → SID → Stage3 的合法因果链，但必须在比较机制时明确标注，不能当作“相同 T5 架构”。
5. **分歧传播链（Experiment 3）**：
   - target 小差异 → RQ-VAE 第 1 epoch 前向：recon loss 完全一致（`0.0005025965074310079`），structure loss 相差 `1.455e-11`；
   - 由该梯度差开始参数更新分叉，epoch 10/100/500/1000 loss 差从 `2.4e-9` 增至 `1.7e-5`；
   - 码字分配差异逐步放大：epoch 100 `raw_unique` 7610 vs 7630，epoch 500 9049 vs 9071，epoch 1000 9482 vs 9451（collision 0.044346 vs 0.047470）；
   - 最终 SID 在 L1 仅 3518/9922 商品码字相同、L2 88/9922、L3/full 0/9922；但商品关系保持度较高：L1 pair 关系一致率 `0.96847`（Jaccard `0.36868`），L2 `0.99921`，L3 `0.99998`；
   - SID 变化派生 T5 `vocab_size/eos_token_id` 变化与 token 分布变化，最终 Stage3 Recall@10 由 `0.104109`（v3）变为 `0.099629`（A），差 `0.0044809`。

## 1. Experiment 1：静态一致性检查

### 1.1 代码与配置

| 检查项 | v3 vs A | 证据 |
|---|---|---|
| 共享 `config/train_config.json` | 相同 sha256 `00ed04f4...2930e64` | `source_compare.json` |
| 模型/损失/距离/训练配置源码 | 逐文件 sha256 相同 | `source_compare.json` |
| 差异源码文件（.py/.json） | 仅 `motifgraphsid.py`、`train_rqvae.py`、`tests/test_trainer_wiring.py` | `source_compare.json` |
| 差异语义 | target 路径/哈希/digest 绑定；`ARM_NAME`/guard；测试断言名字 | 同上 |
| Stage2 运行配置 | 均 `world_size=4`、global batch 16384、1000 epochs、seed 42、确定性环境 | `training_metrics.jsonl`、workspace |
| Stage3 trainer | 同一 `stage3_trainer_sha256` `c7b4e0d3...d32eca`；world_size 4；150 epochs；beam 20；count_only true | 两份 `test_final.json` |

### 1.2 结构监督 target

| 项 | v3 | A | 对比 |
|---|---|---|---|
| sha256 | `5ac79efa...07d541a3` | `4114764c...a71a94ef` | 不同 |
| content digest | `7752d232...08406bb1` | `73083f63...3fb339587` | 不同 |
| shape / dtype | `(9922, 32)` / float32 | `(9922, 32)` / float32 | 相同 |
| `item_ids` / `valid` mask | 相同 | 相同 | 9885 有效行，completely equal |
| 不同元素 | — | — | 293,092 / 317,504（92.3%） |
| max abs diff / mean abs diff | — | — | `1.6466e-6` / `7.0316e-8` |
| p50 / p99 abs diff | — | — | `5.588e-8` / `3.278e-7` |
| row L2 max / mean | — | — | `2.7221e-6` / `5.1227e-7` |
| 有效行 cosine min / mean | — | — | `0.9999999999963` / `0.99999999999984` |
| unit norm | 是 | 是 | norm diff max `1.6857e-7` |

上游定位：
- 两份 target 的训练事件 anchors/targets、catalog 完全一致（`events anchors equal True targets equal True catalog equal True`）。
- v3 target 在运行时重算三个 motif 视图再拟合 fusion readout；A target 由 `tools/research/rq2_multigranularity_geometry.py::run_group`（`:782` `load_views_from_cache()`）读取 `rq2_dataset_cache.npz` 预计算视图后再拟合 fusion readout。事件与有效 mask 相同，差异只能从视图数值/融合训练而来。
- 融合模块代码和初始化在 v3/A 间一致；相同输入/state_dict 下前向不引入额外差异。500-epoch fusion 将视图级微小浮点差异放大到 target 最大 `1.6466e-6`。

### 1.3 RQ-VAE 输出、SID 与 Stage3

| 项 | v3 (E1) | A (E4) |
|---|---|---|
| `item_sids.json` sha256 | `416021b4f405d402146a677f8510aa3d6dece385f0deafb4b8c93246ad17430c` | `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c` |
| target digest | `7752d232...06bb1` | `73083f63...39587` |
| raw unique (三码) | 9,482 | 9,451 |
| collision (三码) | 0.0443458980 | 0.0474702681 |
| L1 unique / L1 max bucket | 46 / 626 | 49 / 605 |
| audit loss | 0.0088243764 | 0.0088499701 |
| SID 四级最大码 | col3 max 786 (768+19 unique) | col3 max 785 (768+18 unique) |
| Stage3 `vocab_size` / `eos` | 790 / 789 | 789 / 788 |
| Stage3 R@5 | 0.0836428225 | 0.0799693202 |
| Stage3 R@10 | 0.1041094784 | 0.0996286130 |
| Stage3 NDCG@5 | 0.0693809897 | 0.0669395683 |
| Stage3 NDCG@10 | 0.0759518799 | 0.0732016658 |
| Stage3 checkpoint sha256 | `ca03fb69...f4a7d319` | `b1f48747...e82d7f1a0` |

同一商品四级 SID 精确相等数：L1 `3518/9922`；L2 `88/9922`；L3 `0/9922`；full `0/9922`。
商品对关系等价性（v3 vs A）：L1 `Jaccard=0.36868`、pair 关系一致率 `0.96847`；L2 `Jaccard=0.09069`、一致率 `0.99921`；L3 `Jaccard=0.16226`、一致率 `0.99998`。

## 2. Experiment 2：目标向量 × 实现交叉交换

### 2.1 实验矩阵与结果

| 组 | 实现 | target | Stage2 SID sha256 | Stage2 collision | R@5 | R@10 | N@5 | N@10 | Stage3 ckpt sha (前 8 位) |
|---|---|---|---|---|---|---|---|---|---|
| E1 (原始 v3) | v3 | v3 | `416021b4...17430c` | 0.0443459 | 0.0836428 | 0.1041095 | 0.0693810 | 0.0759519 | `ca03fb69` |
| E2 (交叉) | v3 | A | `6d469828...c69d3c` | 0.0474703 | 0.0799693 | 0.0996286 | 0.0669396 | 0.0732017 | `b1f48747` |
| E3 (交叉) | A | v3 | `416021b4...17430c` | 0.0443459 | 0.0836428 | 0.1041095 | 0.0693810 | 0.0759519 | `ca03fb69` |
| E4 (原始 A) | A | A | `6d469828...c69d3c` | 0.0474703 | 0.0799693 | 0.0996286 | 0.0669396 | 0.0732017 | `b1f48747` |

- E1/E4 为已有正式结果复用；E2/E3 各为独立 4 卡 1000-epoch Stage2 + 4 卡 150-epoch Stage3 重跑。
- E2/E3 候选树各自通过 18 个测试（`cross_E2_pytest.txt` / `cross_E3_pytest.txt`：18 passed）。
- E2 Stage2 SID 与 E4 **字节一致且 9922/9922 四级 SID 全等**；E3 Stage2 SID 与 E1 **字节一致且 9922/9922 四级 SID 全等**。
- E2/E4 的 1000 epoch `loss`/`recon`/`structure_loss` 最大绝对差均为 `0.0`；E3/E1 同样均为 `0.0`（逐 epoch 指标完全一致）。
- E2 Stage3 `test_final.json` 与 E4 的 4 个指标、`layer_hits`、checkpoint sha256 全部相同；E3 Stage3 与 E1 的 4 个指标、`layer_hits`、checkpoint sha256 也全部相同；证明相同 SID + 配置下 T5 结果可完全复现。

### 2.2 判断的解释

| E2 结果 | E3 结果 | 解释 |
|---|---|---|
| 复现 E4 (`0.099629`, SID 相同) | 复现 E1 (`0.104109`, SID 相同) | 差异由结构监督 target 向量决定；RQ-VAE 实现差异和 T5 trainer/流程不是额外原因 |

交换后结果完全跟随 target 向量，且相同 SID 的 E2/E4 达到字节级 checkpoint 一致；实现代码本身没有独立的可复现差异。

## 3. Experiment 3：微小差异如何被放大

### 3.1 训练过程逐 epoch 指标

来源：E1/E4 的 `training_metrics.jsonl`（E2/E3 与对应 target 完全一致，故遵循同一轨迹）。损失差为 `|v3 - A|`。

| epoch | loss 差 | recon 差 | structure_loss 差 | raw_unique v3 / A | collision v3 / A |
|---|---:|---:|---:|---|---|
| 1 | 0.0 | 0.0 | `1.455e-11` | — | — |
| 10 | `2.416e-9` | `1.091e-10` | `3.056e-10` | — | — |
| 50 | `5.812e-8` | `2.436e-8` | `5.034e-8` | 3738 / 3762 | — |
| 100 | `3.416e-7` | `1.355e-7` | `5.843e-7` | 7610 / 7630 | 0.233018 / 0.231002 |
| 200 | `2.167e-6` | `2.657e-7` | `4.726e-7` | 8018 / 7987 | 0.191897 / 0.195021 |
| 500 | `9.196e-6` | `4.662e-7` | `2.529e-7` | 9049 / 9071 | 0.087986 / 0.085769 |
| 700 | `1.365e-5` | `1.435e-7` | `1.307e-6` | 9398 / 9365 | 0.052812 / 0.056138 |
| 900 | `1.727e-5` | `3.184e-8` | `1.112e-6` | 9500 / 9484 | 0.042532 / 0.044144 |
| 1000 | `1.696e-5` | `1.145e-7` | `9.959e-7` | 9482 / 9451 | 0.044346 / 0.047470 |

### 3.2 参数与 SID 差异

- 最终 RQ-VAE 19 个 state tensors 全部不同；global max abs diff `0.2677051`（`encoder.mlp.7.weight`），相对 L2 差异 `0.2563546`；head checkpoint max abs diff `0.0510450`。
- 最终两套 SID 的逐商品精确一致数：L1 `3518/9922`、L2 `88/9922`、L3 `0/9922`、full `0/9922`（`item_sids.json` sha256 不同）。
- 虽然码字分配明显分叉，商品对关系仍大部分保持：L1 pair 关系一致率 `0.96847`、L2 `0.99921`、L3 `0.99998`；说明是微小数值差异改变量化边界而非系统性破坏语义结构。
- 现有保存工件只保留最终 RQ-VAE/head checkpoint；逐 epoch 直接保存的参数张量与中间 SID 快照未落盘（训练日志仅记录 loss/recon/structure 与评估阶段的 occupancy/collision）。因此上表使用 epoch 级指标追踪首次分歧及放大过程，最终参数差异用最后 checkpoint 直接测量。第 1 epoch `recon` 一致而 `structure_loss` 已不同，直接定位到：初始化/前向主干一致，差异首先从结构监督项进入第一次反向与参数更新。

### 3.3 T5 侧派生配置差异

`stage3_input_config` 的 diff keys 为：`code_path`、`log_path`、`save_path`、`vocab_size`、`eos_token_id`。
- v3: `vocab_size=790`, `eos_token_id=789`（col3 max = 786）
- A: `vocab_size=789`, `eos_token_id=788`（col3 max = 785）
- 其余训练超参数、`stage3_trainer_sha256`、seeded deterministic 流程一致。
- 该差异由 SID 第四级 collision-extension 最大码派生，意味着 T5 embedding 词表尺寸和初始化 RNG 消耗不同，与 SID token 分布变化共同进入最终推荐差异。

## 4. 明确回答

1. **v3 与 A 的实现和训练配置是否完全一致？**
   - 共享模型/损失/优化器/超参/源码哈希一致；源码语义差异仅 target 绑定与 arm 名。
   - Stage3 trainer/超参一致，但由 SID 派生的 `vocab_size` 与 `eos_token_id` 不同（790/789 vs 789/788），不能称完全相同的 T5 输入配置。
2. **结构监督向量的数值差异是否足以复现最终推荐差异？**
   - 是。E2(v3 实现+A target) 完全复现 E4（SID、指标、layer_hits、Stage3 checkpoint sha 全同）；E3(A 实现+v3 target) 完全复现 E1（Stage2 SID、Stage3 四项指标、layer_hits、Stage3 checkpoint sha 全同；R@10 = 0.1041094784）。
3. **两组模型从哪个训练阶段开始不同？**
   - 上游 target 构建：v3 运行时重算视图 vs A 加载缓存视图，经 fusion 放大为 `max abs 1.65e-6` 的 target 差异；
   - RQ-VAE epoch 1：recon loss 相同，structure loss 相差 `1.455e-11`，第一次参数更新即开始分叉；
   - epoch 100 起 occupancy/collision 明显不同；epoch 1000 最终 19/19 参数张量不同、SID hash 不同；
   - Stage3：由 SID 派生的 vocab/eos 不同，随后 T5 输出 R@10 不同。
4. **差异如何从连续向量传递到离散 SID，再影响最终推荐？**
   - target 微小差异 → structure distillation 梯度差 → RQ-VAE 参数/码本边界分叉 → 三码 occupancy 与 collision-extension 码范围变化（col3 max 786→785）→ SID 改变且 T5 vocab/eos 改变 → T5 embedding 初始化与训练轨迹改变 → R@10 0.104109→0.099629。
5. **使用完全相同的 SID 和 T5 配置能否复现完全相同结果？**
   - 能。E2 与 E4 在 SID 字节一致、相同 Stage3 配置下得到相同的四指标、layer_hits 和 checkpoint sha256 (`b1f48747...`)。

## 5. 证据与复算入口

- `results/research/v3_A_determinism_consistency/static_consistency.json`：target 差异、SID/关系指标、epoch trace、参数/head 差异、Stage3 config/metrics。
- `results/research/v3_A_determinism_consistency/source_compare.json`：v3/A 源码逐文件 sha 与 diff 文件列表。
- Stage2 交叉 runs：
  - E2 `stage2_308fa671991b4540804101a4f1d596b0`
  - E3 `stage2_9b4c56f90b8946e5b15b039fc444ad19`
- Stage3 交叉 runs：
  - E2 `results/stage3_T5Train/TIGER_2018_motifgraphsid_cross_E2_rq/logs/Amazon_2018_Instruments/Dec-21-2026_12-51-18/test_final.json`
  - `results/stage3_T5Train/TIGER_2018_motifgraphsid_cross_E3_rq/logs/Amazon_2018_Instruments/Dec-21-2026_13-10-35/test_final.json`
- 原始 v3 `stage2_bf824f427ce640c5892d4158366faa31` / Stage3 `Dec-16-2026_17-21-14`
- 原始 A `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff` / Stage3 `Dec-20-2026_22-59-35`

## 6. 设计含义

- 后续机制对比若要比较“结构监督本身”，Stage3 的 `vocab_size/eos_token_id` 应固定到统一上界（例如固定为 1024 或基于固定码本宽度，禁用 collision-extension 最大值直接决定 T5 词表），否则 SID collision-extension 的微小变化会改变 T5 embedding 矩阵形状与初始化，构成与机制目标耦合的额外变量。
- 本实验没有改动冻结训练协议、seed 或超参，也没有进行多种子或多配置调参。
