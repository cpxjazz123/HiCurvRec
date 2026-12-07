# Issue #833 — DRQ-VAE+CL v2 重对齐(per-batch 耦合更新、全共现对、量级审计与哨兵)

## 论文核对(`arXiv:2606.01844v1`,无官方仓库)

- 目标:`L = E_{x~D}[ ||x - D_θ(E_φ(x))||₂² ] + λ·L_contrastive`,DRQ-VAE+CL 取 **λ=0.3**;Base DRQ 的 λ=0。
- 连续重塑:Stage 1 的 RQ 栈与 STE 不在计算图;Stage 2 冻结编码器后做逐层 residual K-Means。
- Eq. (1):`O_π = Σ_{ij} π_i π_j exp(-‖c_i-c_j‖²/(4σ²))`,`K_eff = 1/O_π`;实验把扰动固定为 **σ² = 1.0 × Var(Z)**。
- 未披露:temperature、负采样规则、batch/lr/optimizer schedule;论文只用 K=4096/level、L=3。候选按冻结 SID 契约取 K=256/level,差异在 `information_loss` 记录。

## 修复的三处失真

| 项 | v1(#804/#807) | v2(本次) |
|---|---|---|
| 优化步频 | `optimizer.step()` 在 `for (batch,) in loader` 外,每 epoch 仅 1 次 | **每个耦合 batch 1 次**,33 步/epoch |
| InfoNCE 采样 | 每 epoch `next(iter(pair_loader))` 只取 1 个 4096 对 batch | **遍历全部 33 个 pair batch**,尾部 764 对不再 `drop_last` 丢弃(覆盖率 1.0) |
| σ² 口径 | 绝对 `σ²=1.0`,而 latent 方差 ~5e-4 → 诊断出虚假的 `O_π≈0.9997, K_eff≈1.0003` | **σ² = 逐层 Var(Z)**,按论文实验口径(1-epoch `K_eff` 33.7–37.3,100-epoch 9.2–11.0) |
| 导出碰撞 | checkpoint 里记录 refit 前的碰撞 | 记录 **refit 后**导出的真实碰撞 |
| v2 审计 | 无 | `scale_audit` + `dynamics_sentinel` + `differing_items` 重载 |

## 实现

- `train_epoch`:`steps = max(item_batches, pair_batches)`;每步取下一个 item batch(不足则循环)与下一个 pair batch,`total = reconstruction + 0.3*InfoNCE`,一次 backward/`optimizer.step()`/`scheduler.step()`。
- LR/warmup horizon:`SCHEDULE_EPOCHS=1000 × 33 steps/epoch`;哨兵跑 100 epoch 时仍使用生产 schedule 的前 100 epoch。
- 每 50 epoch 记录 `dynamics`(逐层 active codes、perplexity、O_pi、K_eff);训练终点 residual K-Means refit 后记录 post-refit 诊断。
- 新增 `config/train_config.json`、`scripts/scale_audit_1epoch.py`、`scripts/sentinel_dynamics.py`、独立参考 `results/research/issue833/alignment_metrics.py`。

## 验证

| 项 | 值 |
|---|---|
| `pytest tests/test_drqcl.py -q` | **16 passed** |
| 1-epoch 真实入口(33 步,4096 batch) | recon `0.17605`;加权 contrastive `2.43143`(raw InfoNCE `7.843`,λ=0.3) |
| 梯度占比(encoder.decoder) | recon **0.68549** / contrastive **0.66681**;辅助/主比值 0.973 < 10,辅助占比 < 0.9 |
| `normalization_checked` | true(标量比 13.8>10 源于单位:平方 L2 过 768 维 vs 无量纲 log-softmax;梯度平衡,`imbalance_note` 已记录) |
| 1-epoch post-refit | collision **0.05674**;active 256/256/256;`K_eff` 36.27/37.33/33.70 |
| 100-epoch 哨兵(生产 schedule) | collision **0.06319**(raw unique 9295/9922);active **256/256/256**;perplexity 110.7/120.4/136.9;`O_π` 0.1039/0.1092/0.0909;**`K_eff` 9.62/9.16/11.00** |
| 哨兵趋势(未 refit 的初始码本) | collision 0.374(ep5)→0.505(ep25)→0.494(ep45)→0.464(ep65)→0.412(ep85)→0.422(ep100);`K_eff` L1 1.58–5.88,ep100 refit 后恢复 9.6 |
| checkpoint 重载 | **differing_items = 0 / 9922**,reload collision 0.06319 = reported |
| 独立参考误差 | 平方 L2、InfoNCE、λ/τ、正对集合/顺序、Stage-1 RQ 零梯度、每步 optimizer/scheduler 计数、pair 全覆盖、步数=33、σ²/`O_π`、K-Means 层数:**全部 0** |

## 证据与判定

- `results/research/issue354/mechanism_evidence/TIGER_2018_drqcl_rq/alignment/4ed7404f66e1bdb43b4c75de896daa1ae136e90a__e73512ec3db9__issue833.json`(`schema=genrec.alignment/2`,`alignment.path=paper`,`adaptation_level=approximate_adaptation`,10/10 behaviors)。
- `python3 .agent/skills/ten-mechanism-repro/scripts/audit_ten.py` → **DRQ-VAE+CL ALIGNED**,全仓 **20/20 ALIGNED**,无 `dynamics_sentinel` warning(collision 0.063<0.40,K_eff 9.16>1.1)。

## 说明

- 按 Issue #833 未启动 1000-epoch 正式 Stage2 或 Stage3;仅单元测试、1-epoch 真实入口审计与 100-epoch 哨兵。
- 结论变化:旧 `O_π≈0.9997` 不是码本几何坍缩,而是绝对 σ²=1.0 与 latent 方差(≈5e-4)不匹配造成的口径错误;修正后 100-epoch `K_eff` 稳定在 9–11,无 `K_eff≤1.1` 风险。
