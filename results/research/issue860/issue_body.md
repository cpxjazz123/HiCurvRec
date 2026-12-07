## 任务定位（两段式工作流 — 开源可复现运行手册归档，严禁启动 Stage2/3 训练）

#859（`PAPER_SECTION_DRAFT` 与 `FINAL_AUDIT_INDEX`，禁训）已完成并关闭：
- 交付英文论文草稿 `PAPER_SECTION_DRAFT.md`、终审总索引 `FINAL_AUDIT_INDEX.json`（含 `issue855/857/858` 全部 **55** 个交付物 SHA-256），并通过 `test_final_package.py`（`3 passed`，含 `.tex` 花括号/列数/math mode 校验）。

本 Issue 为 **开源可复现运行手册归档（禁训）**：在不启动任何训练、不改动任何既有候选树与 `model/*.py` 的前提下，基于 `issue855/857/858/859` 编写可直接供外部审稿人/复现者使用的只读复现指南 `REPRODUCE_GUIDE_V23.md` 与环境/命令只读核验测试，写入 `results/research/issue<编号>/`。

---

## 1. 任务清单（只读生成，无训练、不改候选树）

1. **`REPRODUCE_GUIDE_V23.md`**
   - 清晰列出外部复现 `K_geo v23` 五模体所需步骤：
     - 5 个冻结候选树路径、锁定 Git SHA、对应 `model/*.py` 零 diff 验证命令；
     - 离线核权/目标生成与单一共享算子复验命令（引用 `results/research/issue855/verify_reference.py` 与 `test_verify_v23.py`）；
     - Stage2（4×GPU DDP, `per-rank=1024 / global=4096`, 1000 epochs, `seed=42`）→ C3 SID 准入 → Stage3（4×GPU DDP, 150 epochs, `beam=20`）→ Stage4 审计的精确只读命令模板（所有路径、SHA 与参数严格取自 `FINAL_AUDIT_INDEX.json`，无虚构）。
2. **`test_reproduce_guide.py`（只读静态校验）**
   - 校验 `REPRODUCE_GUIDE_V23.md` 中引用的所有仓库相对路径、脚本名、SHA 均在当前 HEAD 真实存在且与 `FINAL_AUDIT_INDEX.json` 一致。

---

## 2. 硬性约束

- **绝对禁训**：严禁启动任何 Stage2、SID 导出/准入、Stage3 或 Stage4 训练；
- **只读与零改动**：严禁修改任何既有 `stage2_RQ-VAE/TIGER_2018_*` 候选树、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`（INFRA_MODE=FROZEN）；所有产出仅写入 `results/research/issue<编号>/`。

