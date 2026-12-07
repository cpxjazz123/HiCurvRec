## 任务定位（两段式工作流 — 论文最终五表全集汇编与编译验证，严禁启动 Stage2/3 训练）

#865（复杂度与零推理开销实测，禁训）已完成并关闭（`3 passed`）：
- 实测五模体离线构建总耗时 `8.039–61.451 s`（其中纯核计算 `1.043–6.278 s`）；
- 验证 RQ-VAE `1,149,472` 参数五臂一致、辅助读出 `1,056` 参数推理期丢弃、Stage3 T5 非嵌入参数 `5,377,664` 一致、**曲率核新增推理参数 `0` / 推理 FLOPs `0`**，交付 `LATEX_OVERHEAD_TABLE.tex` 与 `OVERHEAD_TABLE.json/.md`。

本 Issue 为 **论文最终五表全集汇编（禁训）**：在不修改任何既有候选树与 `issue855..865` 文件的前提下，于 `results/research/issue<编号>/` 生成并入 `LATEX_OVERHEAD_TABLE.tex` 后的完整五表可编译文档 `APPENDIX_BUNDLE_V23_FINAL.tex` 与编译/校验测试。

---

## 1. 任务清单（只读生成，无训练、不改候选树）

1. **`APPENDIX_BUNDLE_V23_FINAL.tex`**
   - 基于 `issue864 APPENDIX_BUNDLE_V23.tex` 增补 Complexity & Zero Inference Overhead 小节与 `issue865 LATEX_OVERHEAD_TABLE.tex`（逐字包含 + `\label{tab:overhead}` / `\ref{tab:overhead}` 交叉引用）；
   - 执行两遍 `pdflatex` 编译验证 exit 0 且无 undefined reference。
2. **`test_final_bundle.py`**
   - 校验全部 5 份源 `.tex` 表格逐字包含、`\label`/`\ref` 配对完整、花括号/环境平衡及 `pdflatex` 编译通过。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

