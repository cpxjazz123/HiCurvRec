## 任务定位（两段式工作流 — 论文外部方法横向对比表归档，严禁启动 Stage2/3 训练）

#868（`REFERENCE_PROVENANCE_V23`，禁训）已完成并关闭（`60/60` 参照全部溯源验证通过，`3 passed`）。

本 Issue 为 **论文外部方法横向对比表归档（禁训）**：在不启动任何训练、不改动任何既有代码树或十机制目录的前提下，只读扫描仓库中已在同一 2018 Instruments 冻结 Stage3 协议（`n_eval=24772`, `150 epochs`, `beam=20`）下完结并归档 `test_final.json` 的外部代表性 Tokenizer 基线，产出与 `K_geo v23` 五模体并列的论文横向对比表，写入 `results/research/issue<编号>/`。

---

## 1. 任务清单（只读汇总，无训练、不改既有树）

1. **扫描仓库已冻结的外部代表性方法 Stage3 正式结果**
   - 仅读取仓库当前 HEAD 中真实存在的 `results/stage3_T5Train/*/logs/Amazon_2018_Instruments/*/test_final.json` 与 `results/research/issue139/r2_ledger.json`；
   - 筛选满足同 2018 Instruments 冻结协议（`n_eval == 24772`, `num_epochs == 150`, `beam_size == 20`, `seed == 42`）的已完结外部方法（如 `base_rq`、`LETTER`、`CoST`、`QINCo`、`QuaSID`、`DRQ`、`R3-VAE`、`AdaSID`、`ReSID`、`HG-Rec` 等实际存在且完结的 arm，实事求是只列仓库真实存在且符合协议者，严禁编造或推测未完结 arm）。
2. **产出 `BASELINE_COMPARISON_V23.json`、`BASELINE_COMPARISON_V23.md` 与 `LATEX_BASELINE_COMPARISON_TABLE.tex`**
   - 列出方法名、arm 目录、Stage3 generation、`test_final.json` 路径、`hits@10`、`R@10`、`R@5`、`NDCG@10`、`NDCG@5`、以及相对 `base_rq`（`2,093`）和 `K_geo v23` 五模体的差值。
3. **只读一致性校验（`test_baseline_comparison.py`）**
   - 逐条重开原始 `test_final.json` 校验每个数字与 `.tex` 表格逐格一致，确认零笔误。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

