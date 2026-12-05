# Issue #689 — QuaSID 恢复论文离线 HaMR 两类碰撞的触发边界

## 结论

`ALIGNED`。QuaSID 的 HaMR 现在使用论文附录 A.2 的离线设置：`R=1`、`m_full=0.8`、`m_partial=0.5`。此前候选使用 `0.5/0.3`，所以余弦距离 0.6 的完整碰撞与 0.4 的部分碰撞既没有 hinge，也没有编码器梯度。修复只改这两个 margin；损失权重、CVPM/Swing、硬选码、归约与其他配置不变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq` |
| 修复提交 | `e63f61ab985d2f6dfb5c91e599c8638f49fc0f3c` |
| 基提交 | `aa3b06728e97aa55836e59f42a863b927fad2842` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `7d4dc26ace62178901208f054aa1cd67542b4fc8c3d4939d3cc5fd7b07c34492` |
| 参考 | arXiv:2603.00632v1 §4.2.2 式 (11)–(12)、附录 A.2；`reprodce_data/md/03_QuaSID.md` |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/e63f61ab985d__00ed04f4b50e__issue689.json` |

## 偏差与修复

- 旧常数：`MARGIN_FULL=0.5`、`MARGIN_PARTIAL=0.3`。
- 论文离线常数：`m_full=0.8`、`m_partial=0.5`，`R=1`。
- 修复：`quasid.py` 的两个常数改为 `0.8/0.5`，docstring 改引附录 A.2；`quasid.py` 其余内容与新增测试之外无改动。`LAMBDA_FULL=1.0`、`LAMBDA_PARTIAL=0.5`、`HAMMING_RADIUS=1`、CVPM、Swing、硬选码和归约保持原样。

单对贡献（同一输入、同一权重/码本、同一上游梯度）：

| 碰撞 | 距离 | 旧 hinge（单对） | 论文/修复后（单对） | 编码器梯度 |
|---|---|---|---|---|
| full | 0.6 | 0 | 0.2 | 旧 0；新非零 |
| partial | 0.4 | 0 | 0.1 | 旧 0；新非零 |

边界检查：full 在 0.8 处为 0、0.799 处为 0.001、0.9 处为 0；partial 在 0.5 处为 0、0.499 处为 0.001、0.6 处为 0。全部与 `max(0, m − D)` 的独立参考一致（最大误差 5.96e−8）。

## 对齐行为

`results/research/issue689/alignment_check.py` 在真实 `quasid.hamr_loss` 路径上执行，参考侧独立实现 mask/hinge/归约并直接代入 0.8/0.5：

| 行为 | 结果 |
|---|---|
| `paper_offline_margins_restored` | full 0.2、partial 0.1；旧 margin 均为 0；误差 1.19e−8 |
| `hinge_zero_at_and_beyond_paper_margin` | 六个边界距离全部一致；误差 5.96e−8 |
| `noncollinear_encoder_gradient_matches_equation_12` | 非共线输入的前向与梯度误差 0，两侧均非零 |
| `cvpm_excluded_and_out_of_radius_pairs_stay_zero` | 构造正对、重复商品、Hamming 2 的损失与梯度均为 0 |
| `fixed_reduction_weights_and_combined_gradient` | 两个 full + 一个 partial 的组合损失 0.2，梯度误差 4.77e−8；六行全非零 |
| `real_rq_trainer_path_hard_codes_and_paper_margins` | 可追溯三层码本：hard codes `[0,0,0],[0,0,0],[0,0,1],[0,0,1]`；组合损失 0.95（full 0.8 + partial 0.15）；训练/评估/导出码一致；误差 1.19e−8 |
| `inherited_657_686_687_688_regressions` | `pytest tests -q`：28 passed |
| `only_the_two_margins_and_their_test_changed` | 相对基提交只有 `quasid.py` 与 `tests/test_hamr_margins.py` |

新增测试 `tests/test_hamr_margins.py` 在修复前为 7 failed / 1 passed，修复后 8/8；全树 28/28。

## 回归与边界

- #657 同触发假负例掩码、#686 Swing 正对、#687 式 (5b) 归约、#688 训练/HaMR/评估/导出硬选码：全部在 28/28 中通过。
- CVPM 排除对和超出 `R=1` 的对仍精确为零；只有两个 margin 改变合法对的贡献。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` → `ALIGNED (10/10)`；QuaSID 当前候选 `ALIGNED`，证据即本文件对应的 issue689 JSON。
- 按 Issue 要求，本轮不运行完整 Stage2/Stage3；既有 Stage2/Stage3 数字仍绑定修复前源码，只作实验记录，不改变对齐判定。
