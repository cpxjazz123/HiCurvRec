# Issue #691 — QuaSID 按式 (13) 归约两类 HaMR 碰撞对

## 结论

`ALIGNED`。HaMR 的完整碰撞组和部分碰撞组现在各自按式 (13) 的 `|Omega| + epsilon` 归约，`epsilon = 1e-6` 固定为正的小稳定常量，计数会转换为距离张量的 dtype。旧实现使用 `clamp_min(1)`，对非空组等价于精确除以 `N`，对空组除以 1；论文要求 `N + epsilon`。修复只改归约；权重 0.2/0.1、边际 0.8/0.5、半径 1、掩码、硬选码、CVPM、Swing 与其他损失不变。未启动完整 Stage2 或 Stage3。

## 固定身份

| 项 | 值 |
|---|---|
| 候选树 | `stage2_RQ-VAE/reproduce/TIGER_2018_quasid2_rq` |
| 修复提交 | `3c9a3a941fb4f0b5f610a8538ea24745e328a97f` |
| 基提交 | `550932b2b09a21177970a153f70d334f7744aeb2` |
| `config/train_config.json` SHA-256 | `00ed04f4b50ed717e2d7671117bd4ec5f0ba57e9653080f37d25e18ad2930e64` |
| `source_digest` | `766c50bea3fb8be94935d739a8b331caa387719e242978d4f20c487e808bc220` |
| 参考 | arXiv:2603.00632v1 §4.2.2 式 (13)；`reprodce_data/md/03_QuaSID.md` |
| 证据 | `results/research/issue354/mechanism_evidence/TIGER_2018_quasid2_rq/alignment/3c9a3a941fb4__00ed04f4b50e__issue691.json` |

## 偏差与修复

- 旧式：`sum(hinge) / max(count, 1)`。非空组为 `/N`；空组为 `/1`（分子为零所以仍是零）。
- 式 (13)：`sum(hinge) / (N + epsilon)`，`epsilon > 0` 为固定小常量。
- 修复：新增 `HAMR_EPSILON = 1e-6`，两个分母改为 `count.to(dist.dtype) + HAMR_EPSILON`。计数包含所有合格对（包括 hinge 为零的对）；空组分子为零，贡献与梯度仍精确为零。
- epsilon 取值依据：论文只规定 `epsilon > 0`，未公布数值；`1e-6` 是项目的小稳定常量，在 float32 下对小计数的分母仍可表示，避免旧 `clamp_min(1)` 的隐式 `N` 约简；不扫描、不按指标选择。分母沿用距离/分子的 dtype（生产 float32，显式高精度对照使用 float64）。

## 对齐行为

`results/research/issue691/alignment_check.py` 在真实 `quasid.hamr_loss` 调用上执行；参考侧独立实现 mask/hinge 并显式使用 `N + 1e-6`。

| 行为 | 新值 | 旧值 | 结果 |
|---|---|---|---|
| 单组 full，N=2，距离 0.6 | 0.03999998 | 0.04 | 高精度误差 8.67e−18；旧/新差可分辨 |
| 单组 partial，N=2，距离 0.4 | 0.009999995 | 0.01 | 高精度误差 8.67e−18 |
| 含零 hinge 合格对，N=4 | 0.07999998 | 0.08 | 零 hinge 对仍计入分母 |
| 两组不同计数（full N=4，partial N=2） | 0.0399999875 | 0.04 | 两组各用自己的 `N+ε` |
| 真实 RQ float32 路径（full 4 / partial 8） | 0.18999995 | 0.19 | 对独立 float32 参考与梯度误差 1.16e−8 |
| 两组为空 / CVPM 排除 / 重复商品 | 0 | 0 | 值与梯度精确为零 |

真实路径沿用可追溯三层码本：hard codes `[0,0,0],[0,0,0],[0,0,1],[0,0,1]`，训练/评估/导出逐位一致，CVPM 掩码与独立实现精确一致。

## 回归与边界

- `#690` 权重 0.2/0.1、`#689` 边际 0.8/0.5 与 R=1 保持；`#688` 跨路径硬码、`#687` 式 (5b)、`#686` Swing、`#657` 双塔/CVPM 保持。
- 新增 `tests/test_hamr_reduction.py`：修复前 6 failed；修复后 8/8。既有 `#690` 权重比断言放宽到 1e-4 以容纳 `N+ε` 的派生比例差；`#689`/`#690` 测试的独立参考分母同步为 `N+ε`。
- 全树 `pytest tests -q`：**42 passed**。
- 相对基提交 `550932b2` 只有 `quasid.py` 与三个 HaMR 测试文件变更。
- 审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .` → `ALIGNED (10/10)`；QuaSID 当前候选 `ALIGNED`，证据即上表 JSON。
- 按 Issue 要求，本轮未运行完整 Stage2/Stage3；既有实验数字仍绑定修复前源码，只作实验记录，不改变对齐判定。
