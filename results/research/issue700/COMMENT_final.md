## #700 冻结 graphffl 基线校准完成

三次同配置全链复跑（同一冻结树、seed 42、Stage2 1000 epochs 四卡、Stage3 150 epochs/beam 20、Stage4 审计、R2 归档）：

| 运行 | Stage3 generation | hits / 24,772 | R@10 | Stage4 | R2 |
|---|---|---|---:|---|---|
| R1 | `Dec-06-2026_08-42-58` | 2,307 | 0.0931293396 | PASS | `r2:genrec/369/` |
| R2 | `Dec-06-2026_08-57-46` | 2,206 | 0.0890521557 | PASS | `r2:genrec/370/` |
| R3 | `Dec-06-2026_09-10-38` | 2,324 | 0.0938155983 | PASS | `r2:genrec/371/` |

原始 `#498` 单次 **2,304** 仅披露、不参与计算。

- 基线范围：**min 2,206 / median 2,307 / max 2,324**；span **118**（<150）。
- **新 `baseline_ref(ffl) = 2,324`**
- **新 `S(ffl) = 2,354`**
- 复评：`#683` 2,321 **未通过**（低 33）；`#685` 2,264、`#665` 2,253 更低（仅记录）。
- 单次 2,304 位于范围内，`m3` 式单次高估在 ffl 上未复现；H1（单次高估）被否定，H0（单次代表）成立。

证据：`results/research/issue700/{REPORT.md,analysis.json,VERDICT.md}`；三次 Stage2 SID 指标记录在 `results/stage2_RQ-VAE/TIGER_2018_graphffl_rq/stage2_metrics/`；提交 `2240ab9057` + `0f64c95b55`。

结论：ffl 仍未通过。按 issue 规则，下一步自主新建下一个 ffl 专家机制 Issue（magnetic Laplacian complex-phase embedding）。
