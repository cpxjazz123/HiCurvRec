# Issue #350 — verdict

| # | 要求 | 实际值 | 证据 | 判定 |
|---|---|---|---|---|
| C1 | 唯一机制：输入与唯一重建目标=无向邻居多热；加权 BCE；无二元对比 | `nbrvec.py`/`weighted_bce`、`BEHAVIOR_WEIGHT_MAX=0`、输入文件=多热矩阵 | 源码 | PASS |
| C2 | 手算小图/隔离/梯度/非退化 | 6 个机制测试全过 | `tests/test_neighbors.py` | PASS |
| C3 | Stage2 1000 epoch | 完成（0.169–0.18 s/epoch） | run `stage2_2a55fdc1…` | PASS |
| C4 | 闸门 collision < 0.40 | 0.1093（quant 0.742 告警、rank 4.24） | `sid_quality` | PASS |
| C5 | 重载激活、哈希、占用、碰撞、P/N/C、留出重建 | 邻居 recall@deg 8.5%（留出 21 件=0）；边对 same-L1 13.1% vs 随机 3.9%、same-L1L2 0.895% vs 0.090%；9 个零度商品 | `ACTIVATION_350.json` | PASS（重建弱） |
| C6 | Stage3 冻结协议 | 150 epoch，R@10 0.081544；基线复现一致 | `test_final.json` | PASS |
| C7 | 配对 R@10 提升 CI 下界>0 | Δ = −0.022041，CI [−0.025028, −0.018933] | `ANALYSIS_350.json` | **FAIL** |
| C8 | 四档 + 无直接边有共同邻居 | 1–5 −12；6–20 −63；21–100 −82；>100 −23；无直接边层 11,500 行净 −319（Δ −0.0277） | 同上 | **FAIL** |
| C9 | 逐步 beam 分档 | `decode_trace.npz`（零失配），分档 L1/L2/L3 在 ANALYSIS | trace | PASS |

## 结论与知识增量
- 输入/目标整体替换为邻居多热在多热维度（9922 维、稀疏）下显著劣化：R@10 −2.2 个点，四档与无直接边层全部为负。
- 机制确实激活（邻域 SID 共享约为随机的 3.4×/10×），但解码器的邻居重建仅 8.5%，留出商品 0%——重建目标本身没有被学到，
  与"输入过宽、每商品正例占比极低"一致。下一轮若延续该方向，必须先解决稀疏重建（如维度压缩或近邻负采样），而不是直接进 Stage3。

## 关闭检查
1. 生产代码：是。2. 测试已执行：是（6 单测、smoke、闸门）。3. 训练：是（run + Stage3 + trace）。
4. Infra 边界：FROZEN 遵守（未改 tools/assets/基线；模型内声明 INPUT_DIM 属机制层）。5. 无剩余任务：是。
归档：`r2:genrec/140/`（44 文件）；SID `1e015145…`；checkpoint `a9655599…`。
