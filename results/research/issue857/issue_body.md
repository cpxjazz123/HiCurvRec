## 任务定位（两段式工作流 — 第一段：论文定稿包汇总归档，严禁启动 Stage2/3 训练）

#855（`K_geo v23` 五模体单一共享算子端到端一致性复验，禁训）已完成并关闭（`PASS`）：
- 单一共享 `K_geo v23` 公式（无模体分支、无查表、无 `K_- * K_+`）在五模体（`wedge 230,728`、`m4 786,506`、`m3 146,894`、`recip 7,156`、`ffl 71,310` 边）上重算核权与冻结臂最大绝对误差全部为 **`0.0`**，目标坐标 Procrustes 残差全部在 `2.42e-8 .. 2.52e-8` SVD 容差内，零曲率 `K≡1`、正定有界零对角全部通过；
- 五臂 `model/*.py`（20/20 文件）与各自源基线逐字节一致；五臂 Stage4 审计全部 `PASS`、`archive_ready=true`，R2 账本与 5 份独立 replay 全部一致；只读核验测试 `3 passed`。

本 Issue 为 **论文定稿归档（禁训）**：基于 GitHub 已固化的只读证据（`SUMMARY_V23.json`、`VERIFY_V23.json`、`LEDGER_CROSSCHECK.json` 及 `#830/#834/#839/#849/#853` 诊断证据），在 `results/research/issue<编号>/` 生成可直接用于论文正文与附录的完整定稿数据包 `PAPER_PACKAGE_V23`。

---

## 1. 定稿汇总任务（只读整理，无训练、不改候选树）

1. **生成论文主表与配对检验总表（`MAIN_TABLES.md` / `MAIN_TABLES.json`）**
   - 汇总五类模体（`graphwedge`, `graphm4`, `graphm3`, `graphrecip`, `graphffl`）的完整对比数据：
     - 冻结欧氏基线（含 `m3`/`recip`/`ffl` 三 seed 明细与均值）、Stage-1 参照、历史最佳单核（如 `wedge v11 2,569`、`ffl v9 2,437`）、最终统一核 `K_geo v23` 实跑成绩；
     - 全部指标：`hits@10`、`Recall@10`、`Recall@5`、`NDCG@10`、`NDCG@5`、相对基线增益（hits 与 win/loss）、L1/L2/L3/full-SID 首失分布、`L2|L1`、`L3|L2`、Stage2 `l1_hard_er`、L1/L2/L3 collision、occupancy、P/N/C、`base_rq`（`2,093`）、`R2 163`（`2,550`）与 `R2 123`（`2,566`）对照。
2. **生成统一公式与硬约束证明摘要（`FORMULA_AND_REFUTATIONS.md`）**
   - 整理 `K_geo v23` 完整数学定义（`score()`、`amplitude()`、纯流形参数化、零曲率退化 `K≡1`、正定有界对称性）及 5 模体各自的流形标定参数（`c`、`gain`、`alpha`、`w`、`gate`）；
   - 汇总 `#830`（合法前沿 `v21`）、`#834`（局部块权重符号 `v22`）、`#839`（平衡分支中心化 `v23`）、`#849`（算子层 `H1–H5 REFUTED`）与 `#853`（对齐层 `H1–H6 REFUTED`）的完整定量反证矩阵。
3. **可复现索引清单（`REPRODUCIBILITY_MANIFEST.json`）**
   - 索引 5 个最终臂目录、Git SHA、target SHA、SID SHA、Stage3 checkpoint SHA、Stage4 审计文件路径与 R2 路径（`r2:genrec/{428,425,431,432,433}/`），并验证所有引用路径与数值在仓库当前 HEAD 100% 存在且一致。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

