# Issue #961 — CARD / NU-RQ-VAE（TIGER_2018_card_rq）实现与 v2 对齐

日期：2026-12-09。论文：arXiv:2604.26427v1（`reprodce_data/md/26_CARD.md`）。
范围：新 ARM、机制测试、作者代码对照、1-epoch `scale_audit`、50-epoch
`dynamics_sentinel`、`genrec.alignment/2` 证据。**未启动正式 1000-epoch Stage2 / Stage3。**

## 1. ARM 与实现

树：`stage2_RQ-VAE/reproduce/TIGER_2018_card_rq/`。

- RQ 核心保持基线：硬最近邻、逐层残差、STE、commitment+codebook、
  3×256×32、KMeans 初始化、SID 导出。
- `card.py`：Kumaraswamy CDF/分位数 `x=sigmoid(z)`、`a=softplus(a_raw)+1e-6`、
  `b=softplus(b_raw)+1e-6`、`y=1−(1−x^a)^b`，逆变换按作者 `_kuma_h_inv`。
- `model/model.py`：`d=T(h)` 后做 RQ，解码前 `ĥ=T^{-1}(d̂)`；
  `L_NUQ=||T^{-1}(T(h))−h||²`，总损失 `recon + quant + 1.0·L_NUQ`。
- 训练步频：per mini-batch `optimizer.step()`/`scheduler.step()`（3 步/epoch，
  `total_steps=3000`）。

### 适配假设（approximate_adaptation）

- 论文的视觉语义单元（SigLIP2 图像卡）不移植；沿用冻结 Sentence-T5 768-d 向量。
- 冻结 3×256×32、batch 4096、1000 epoch；作者为 4×256×32、batch 1024。
- 论文在 CDF 前归一化 `x`，作者代码直接 `sigmoid(h)`；本项目冻结 encoder 的
  latent `σ≈0.007`，原样 sigmoid 退化。`card.py` 因此在 sigmoid 前加入
  **可学习逐维仿射**（按训练集统计初始化，随 checkpoint 保存），Kumaraswamy
  `a/b` 与仿射均可训练。
- **最早退化与最小修复**：有界变换空间里空码无法回流。哨兵记录的五次尝试
  （无仿射、固定仿射、逐 epoch 仿射、可学习仿射、逐 step 死码复活）见证据
  `dynamics_sentinel.fix_log`；最终在每个 mini-batch 更新后，用当前残差样本复活
  本步零使用的码字。硬最近邻、残差、STE 与三个损失均未改。

## 2. 作者代码对照（path A）

`results/research/issue961/author_parity.json`：同一组 `a_raw/b_raw` 与输入，
与 `reprodce_data/code/CARD/nu-rq-vae/models/nu_rqvae.py` 的 `_kuma_h` /
`_kuma_h_inv` 对比：

| 项 | 最大绝对误差 |
|---|---|
| forward | 0.0 |
| inverse | 0.0 |
| grad a_raw | 0.0 |
| grad b_raw | 0.0 |
| `T^{-1}(T(h))` roundtrip | 1.9e-6（1e-6 clamp 导致） |

作者文件缺失的 `rqvae4.models.*` 依赖用 stub 提供，仅调用其变换方法。

## 3. 机制测试

`genrec_env_v2/bin/python3.9 -m pytest tests/test_card.py -q` → **7 passed**：
可逆性、逐维单调、`a_raw/b_raw` 梯度、`λ_NUQ=0` 无额外项、per-batch 步数、
导出码与重载一致、配置常量。

## 4. 1-epoch scale audit

`results/research/issue961/scale_audit.json`（真实入口，单卡 global 4096）：

| 项 | 值 |
|---|---|
| steps/epoch | 3（per-batch） |
| losses | reconstruction `5.037e-4`、quantization `1.064e-2`、nuq `6.46e-16` |
| grad share | reconstruction `0.168`、quantization `0.984`、nuq `1.04e-11` |
| collision after 1 epoch | `0.03255` |
| active codes | `[256, 256, 256]` |
| reload differing items | `0` |

quantization 是主项；nuq 为一致性项（可逆误差 1e-6 量级），不构成辅助项主导。

## 5. 50-epoch dynamics sentinel

`results/research/issue961/dynamics_sentinel.json`：collision `0.1274`、
active codes `[120, 256, 256]`、`K_eff_per_level=[7.59, 157.7, 208.6]`、
`O_pi=0.132`、checkpoint reload `differing_items=0`。
Level-0 活跃码 120/256 作为观察项记录；未触发 `collision>0.40` 或 `K_eff≤1.1` 闸门。

## 6. 对齐证据

证据：`results/research/issue354/mechanism_evidence/TIGER_2018_card_rq/alignment/
b58e5bb4c417__6551f6f2a016__issue961.json`（`genrec.alignment/2`，`path=code`，
9 条 behaviours 全部 `passed=true`）。`ACCEPTANCE.json` 已登记
`CARD / NU-RQ-VAE`。

审计：`python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py --repo .`
→ **ALIGNED (24/24)**，`UNVERIFIED 0`。

## 7. 约束

未启动正式 1000-epoch Stage2、未启动 Stage3、未修改其他 ARM。
