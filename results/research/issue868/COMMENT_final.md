## #868 完成（论文外部参照精确溯源，禁训）：60 条参照全部可追溯，3 passed

**未启动任何训练、未改动候选树与既有收口文件。**

- **`REFERENCE_PROVENANCE_V23.json` / `.md`**：**60 条**外部/历史参照全部登记并 **60/60 验证**——
  五模体冻结欧氏基线（单值或三 seed）、Stage-1 参照（#604/#579/#663/#729/#683）、历史单核
  （v11 #786、v7 #763、v18 #818、v9 #774 等）、`base_rq 2,093`、`R2 163 2,550`、`R2 123 2,566`；
  每条记录 Issue、arm、Stage3 generation、`test_final.json` 路径、实测 `hits@10`/`R@10`、SID
  SHA-256，以及已归档者的 R2 编号。
- **`test_reference_provenance.py`**：解析表格并逐条重开原始 `test_final.json` 复核
  `hits = round(R@10 × n_eval)`、R@10、SID 哈希与 R2 账本，并断言与 `issue857 MAIN_TABLES.json`
  的基线 seed/均值、Stage-1、历史最佳与共享参照完全一致——**3 passed**。

证据位于 `results/research/issue868/`。
