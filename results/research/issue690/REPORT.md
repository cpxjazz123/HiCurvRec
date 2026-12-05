# Issue #690 — QuaSID 对齐论文公开参考下的 HaMR 损失权重

## 结论

`ALIGNED`。HaMR 的完整碰撞权重改为 `lambda_full=0.2`、部分碰撞权重改为 `lambda_partial=0.1`，即 QuaSID arXiv:2603.00632v1 §5.6 公布的 Amazon-Beauty 参考组合。此前候选为 `1.0/0.5`，在边际、掩码、硬码、归约和上游梯度都相同的情况下，两项 HaMR 贡献及各自的直接编码器梯度整体大 5 倍；完整碰撞权重还超出附录 A.2 的离线验证范围 0.05–0.8。修复只改这两个系数；未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq` |
| 修复提交 | `550932b2b09a21177970a153f70d334f7744aeb2` |
| 基提交 | `e63f61ab985d2f6dfb5c91e599c8638f49fc0f3c` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `218194ee7f1327ba1c3822069065448fbf510372ef8d924a5262a01b27419644` |
| 参考 | arXiv:2603.00632v1 §4.2.2、§5.6；附录 A.2；`reprodce_data/md/03_QuaSID.md` |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/550932b2b09a__00ed04f4b50e__issue690.json` |

## 偏差与修复

- 旧系数：`LAMBDA_FULL=1.0`、`LAMBDA_PARTIAL=0.5`。
- 论文公开参考：`lambda_full=0.2`、`lambda_partial=0.1`（§5.6；附录验证范围完整碰撞 0.05–0.8、部分碰撞 0.01–0.8）。
- 修复：只改这两个常数与 docstring。`R=1`、`m_full=0.8`、`m_partial=0.5`、恒等/硬选码、CVPM、Swing、归约、`LAMBDA_CL=0.1` 与其他损失均不变。
- 不扫描权重、不用本仓库指标选权重；0.2/0.1 是论文明确公开的固定组合。

## 对齐行为

`results/research/issue690/alignment_check.py` 在真实 `quasid.hamr_loss` 调用上执行；参考侧独立实现 mask/hinge/归约并显式代入 0.2/0.1（旧值对照用 1.0/0.5）。

| 行为 | 新值 | 旧值 | 结果 |
|---|---|---|---|
| 单对 full（距离 0.6） | 0.04 | 0.20 | 5 倍；对参考误差 2.57e−9 |
| 单对 partial（距离 0.4） | 0.01 | 0.05 | 5 倍；对参考误差 3.02e−9 |
| 组合（两 full + 一 partial） | 0.04 | 0.20 | 5 倍；损失/梯度误差 1.03e−8 |
| 真实 RQ 路径（full 均值 0.8 + partial 均值 0.3） | 0.19 | 0.95 | 5 倍；误差 1.25e−8 |
| full / partial 直接编码器梯度 | — | — | 新梯度与独立参考 ≤1e−6；旧梯度/新梯度 = 5 |

真实 RQ 路径使用与 #689 相同的可追溯三层码本：hard codes `[0,0,0],[0,0,0],[0,0,1],[0,0,1]`，训练/评估/导出逐位一致；CVPM 掩码与独立实现精确一致。

## 回归与边界

- `#689` 边际保持：0.8/0.5 处 hinge 为 0，0.799/0.499 处按新权重分别为 2e−4 / 1e−4；数值误差 1.19e−8。
- CVPM 构造正对、重复商品、Hamming 2（超出 R=1）在距离 0.1 时损失与梯度仍精确为零。
- 全树 `pytest tests -q`：**34 passed**。`#689` 的边际测试改为按模块当前权重计算组合值，保持其验证对象是边际/硬码而非旧权重尺度；#657/#686/#687/#688 回归全部保持。
- 相对基提交 `e63f61ab` 只有 `quasid.py`、`tests/test_hamr_margins.py`（权重无关化）与新增 `tests/test_hamr_weights.py` 变更。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` → `ALIGNED (10/10)`；QuaSID 当前候选 `ALIGNED`，证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字仍绑定修复前源码，只作实验记录，不改变对齐判定。
