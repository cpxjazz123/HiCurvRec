# Issue #676 — LETTER 协同与多样性正则按固定系数合入梯度

固定 ARM:`stage2_RQ-VAE/reproduce/TIGER_2018_letter5_rq/`。修复前 `d474e19875af`(#674 终态),修复提交 `46ef6fdbfa3c`;配置 SHA-256 `00ed04f4b50e…` 不变。

## 偏差

- 作者 `RqVae.compute_loss` 构造固定系数加权和,`Trainer._train_epoch` 直接反传。
- 旧候选在 `LetterAux.step` 里把两项正则梯度按已有编码器基础梯度范数压到最多其 10%,再乘 0.2:`scale = 0.2 * min(1, 0.1*‖g_native‖ / ‖g_aux‖)`。基础编码器梯度接近 0 时 `scale=0`,连只更新码本的多样性梯度也被清零。

## 修复

- `letter2.py`:删除 `GRAD_CAP`、`native/aux/scale` 计算与 `weight` 乘法;`step(raw_module, epoch=None)` 直接把 `COEFF_COLLAB*collab + COEFF_DIV*div_loss` 的梯度加到参数现有梯度上。
- `train_rqvae.py`:删除 `LETTER_AUX_WEIGHT`/`letter_aux_weight`;训练循环每个 epoch 直接调用 `letter_aux.step(raw_module, epoch)`。
- 保持:#674 自首轮恒定启用、#656 公式与梯度目标、批内取样、`COEFF_COLLAB=0.10`/`COEFF_DIV=0.01`、全局梯度裁剪、冻结协议。

## 修复前后对照

同一批次、初始参数、正例与固定系数;参考值 = 基础梯度 + `0.10*∇Eq.(3)` + `0.01*∇mean Eq.(4)`。

| 场景 | 修复前 `d474e19` | 修复后 `46ef6fd` |
|---|---|---|
| 普通更新:与参考最大绝对误差 | 9.154e-03(scale 0.0903) | 0.0 |
| 普通更新:实际加入的正则梯度范数 | 1.683e-04 | 9.322e-03 |
| 近零编码器基础梯度:与参考最大绝对误差 | 9.322e-03(scale 0) | 0.0 |
| 近零编码器基础梯度:实际加入的正则梯度范数 | 0.0 | 9.322e-03 |
| 参考的多样性码本梯度范数 | 5.441e-01 | 5.441e-01 |

首轮/次轮启用(修复后):epoch 1 `collab=4.3741, div=8.1587`;epoch 2 `collab=4.3741, div=6.8457`,两项均参与。

## 回归

- #656 六项(容量约束聚类、Eq.(4) 值、仅码本多样性梯度、原始内积协同、批内 CF 行、真实路径梯度)全部通过。
- 自首轮恒定启用(epoch 1/2)、硬选码 `argmin` 一致、`rq.state_dict` 重载 token 一致。
- LETTER5 测试 10/10 通过。
- 配置未变;按 issue 限制,未运行完整 Stage2 或 Stage3。

## 产物

- 证据:`results/research/issue354/mechanism_evidence/TIGER_2018_letter5_rq/alignment/46ef6fdbfa3c__00ed04f4b50e__issue676.json`(ALIGNED,含前后源码 SHA-256)。
- 检查器:`results/research/issue676/alignment_check.py`;对照表:`results/research/issue676/letter_gradients.md`。
