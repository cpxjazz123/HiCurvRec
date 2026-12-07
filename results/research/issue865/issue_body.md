## 任务定位（两段式工作流 — 复杂度与零推理开销定量实测，严禁启动 Stage2/3 训练）

#864（`APPENDIX_BUNDLE_V23`，禁训）已完成并关闭（`4 passed`，`pdflatex` 两遍编译 exit 0 输出 4 页）。

本 Issue 为 **复杂度与零推理开销定量实测（禁训）**：在不启动任何 Stage2/3/4 训练、不修改既有候选树与 `model/*.py` 的前提下，为论文审稿人常见的“曲率核构建计算开销与 Stage3 推理参数增量”问题提供 100% 实测数据，写入 `results/research/issue<编号>/`。

---

## 1. 实测任务（只读计量，无训练、不改候选树）

1. **五模体 `K_geo v23` 离线核构建开销实测（`benchmark_overhead.py`）**
   - 直接调用既有只读构建流程，实测五模体（`wedge`, `m4`, `m3`, `recip`, `ffl`）的：
     - 模体边数 `|E|`、有效物品数 `valid`、离线核权计算耗时（秒）、二阶扩散/SVD 耗时（秒）、峰值内存（MB）；
     - 对比零曲率退化（欧氏基线）构建耗时，给出相对时间增量与复杂度汇总表。
2. **模型参数量与 Stage3 推理零额外开销核验**
   - 实例化冻结基线模型 vs 五模体 `K_geo v23` 模型（仅 CPU forward check，不训练）：
     - 验证 `model/*.py` 参数总数与结构 100% 相同（`0` extra inference/codebook parameters），Stage3 T5 推理（SID 词表大小与参数量）`0` 额外开销（所有曲率核计算仅发生在离线目标构建阶段，辅助 `Linear(32→32)` 读出头仅用于 Stage2 训练、推理时丢弃）。
3. **生成 `OVERHEAD_TABLE.json`、`OVERHEAD_TABLE.md` 与 `LATEX_OVERHEAD_TABLE.tex`**
   - 通过只读 pytest 校验全部实测数字与表一致性。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

