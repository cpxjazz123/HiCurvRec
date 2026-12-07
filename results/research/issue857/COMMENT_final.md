## #857 完成（论文定稿归档，禁训）：PAPER_PACKAGE_V23 已交付

**三份定稿数据包全部生成并通过只读验收；未启动任何训练、未改动候选树。**

### 交付物

1. **`MAIN_TABLES.md` / `MAIN_TABLES.json`**：五模体完整对比
   - 冻结欧氏基线（m3/recip/ffl 三 seed 明细与均值）、Stage-1 参照、历史最佳单核、最终 v23：
     wedge `2,497`（+46 vs #501 2,451）、m4 `2,372`（+66 vs #495 2,306）、
     m3 `2,414`（+112.67 vs #653 mean 2,301.33）、recip `2,289`（+54.67 vs #719 mean 2,234.33）、
     ffl `2,292`（+13.00 vs #700 mean 2,279.00）；
   - hits/R@10/R@5/NDCG@10/@5、相对基线的 24,772 行配对 win/loss、L1/L2/L3/full 首失、
     L2|L1、L3|L2、Stage2 `l1_hard_er`、三层碰撞、occupancy、P/N/C、`base_rq 2,093`、
     `R2 163 2,550`、`R2 123 2,566`。
2. **`FORMULA_AND_REFUTATIONS.md` + `FORMULA_PARAMS.json`**：单一共享 K_geo v23 算子数学定义、
   五模体标定参数（`c`、`gain`、`alpha`、`gate`、`w`、有效权重），以及
   #830/#834/#839/#849/#853 的完整定量反证矩阵（含 `#849` 算子层 `H1–H5`、`#853` 对齐层 `H1–H6`）。
3. **`REPRODUCIBILITY_MANIFEST.json`**：五臂目录、Git SHA、target/SID/checkpoint SHA、Stage4
   审计文件与 R2 路径；`all_paths_present=true`，target/SID 哈希在当前 HEAD 全部复核一致。

只读验收测试通过；证据位于 `results/research/issue857/`。
