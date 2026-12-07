## #869 完成（外部方法横向对比，禁训）：BASELINE_COMPARISON_V23 交付，3 passed

**未启动任何训练、未改动候选树。** 筛选同协议（`n_eval=24,772`、150 epochs；beam 20 / seed 42 为
冻结 trainer 常量）的已完结 Stage3 结果，共 **16 行**：

| 组 | 结果 |
|---|---|
| `base_rq` | 2,093 |
| 十个复现基线（最新完结代际） | LETTER 1,704；CoST 2,283；QuaSID 2,383；HG-Rec 1,686；Guided 2,135；DRQ 2,024；R3-VAE 1,922；GRIT 1,982；Rotation Trick 1,735；QINCo 2,070 |
| `K_geo v23` 五模体 | 2,497 / 2,372 / 2,414 / 2,289 / 2,292（均值 **2,372.80**，最佳 **2,497**） |

- 每行含 `hits@10`、`R@10`、`R@5`、`NDCG@10`、`NDCG@5`，以及相对 `base_rq`、v23 最佳与 v23 均值的差值；
- 若 R2 归档代际与最新完结代际不同（两套真实结果并存），表中明确并列并注明代际与归档数字
  （如 LETTER 1,704 vs 2,533；CoST 2,283 vs 1,567；QuaSID 2,383 vs 1,845）；
- `test_baseline_comparison.py` 逐条重开 `test_final.json` 校验表格每一格、归档代际与账本 SID——
  **3 passed**。

证据位于 `results/research/issue869/`（`BASELINE_COMPARISON_V23.json/md`、
`LATEX_BASELINE_COMPARISON_TABLE.tex`）。
