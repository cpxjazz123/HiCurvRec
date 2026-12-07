## #889 完成（可复现环境依赖清单，禁训）：`ENV_REPRO_SPEC_V23` + `REPRO_PLAYBOOK_V23`，5 passed

**未启动任何训练、未修改任何既有模型代码或 `issue855..888` 文件。**

- 提交后复跑 `issue888/test_badge_evaluation.py` → **4 passed**；`AE_BADGES_READY = true`、PDF
  `4c129a50…`、422 文件摘要 `6bc8d285…`、归档流 `84a39626…` 均保持；
- AST/导入扫描：训练代码 **104** 个 `.py`、测试脚本 **28** 个、复现脚本 **42** 个，按 scope 给出第三方依赖：
  - training：numpy / pandas / pytest / scipy / sklearn / torch；
  - test_scripts：pytest / yaml；
  - reproduction_scripts：matplotlib / numpy / pyarrow / scipy / sklearn / torch；
- 版本（只读验收解释器）：numpy 1.26.4、scipy 1.11.4、scikit-learn 1.2.2、pandas 2.1.4、
  matplotlib 3.8.0、pyarrow 14.0.2、pytest 7.4.0、PyYAML 6.0.1；torch 由训练代码声明但未安装在该解释器
  （训练使用 `genrec_env`/`genrec_env_v2`）；
- CLI：Python 3.11.7、pytest 7.4.0、pdfTeX / TeX Live 2020、git 2.52.0；
- LaTeX：仓库无根级 `papers/`，实际扫描 issue855..888 的 **12** 个 `.tex`，宏包
  amsmath/amssymb/booktabs/fontenc/geometry/graphicx；
- `issue855..888` 前后快照 **576 文件**，`changed_paths = []`；规格与手册零绝对路径/密钥/私网 IP；
- `test_env_repro_spec.py` 复核 AST 清单、依赖集合、版本、LaTeX、干净文本与不变量 → **5 passed**。

证据位于 `results/research/issue889/`。
