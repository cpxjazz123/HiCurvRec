# #351 Stage2 完成（闸门通过，含告警）

- run `stage2_88520613cd2643d6b746206c9e398d67`；1000 epoch；导出复算一致（`tokens_match=true`）。
- `sid_quality`：**ALLOW**（collision 0.1041 < 0.40），但两个诊断告警：quant_error 0.027 < 0.035（码本复现向量而非泛化结构）；
  effective_rank 9.22 > 8.0（编码器未有效组织输入）。
- §63：L1 hard ER 66.31、refinement 1.763 bits、conditional G3 1.501 bits、P/N = 0.1023 / 0.0150。
- 激活：回归 MAE 0.543、Spearman 0.338，预测均值 0.615 vs 目标 0.072（相似度被压缩到高值）；
  高 J 对 same-L1 29.0% vs 低 J 5.8%，same-L1L2 19.7% vs 0.54% —— 结构进入 SID，但回归本身偏弱。
- Stage3 已按冻结协议派发（variant `TIGER_2018_jaccard_rq`）。
