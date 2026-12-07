# Issue #889 RUN_LOG — reproducible environment spec (no training)

- issue: #889 【图结构监督迭代】可复现环境依赖清单与 issue888 复验归档(禁训):生成只读环境规格
  ENV_REPRO_SPEC_V23 与复现手册
- issue body sha256: `8c6304f2f2311239b2ccab27658248bf262c9e5f4d56f4784e6553e434e4e5c1`
- locked repo SHA: `e3f1e3786f9200cf5ba7089f6bd3a897fbdb7102`
- INFRA_MODE: **FROZEN** — 原句 "禁止修改任何已有模型代码及 `results/research/issue855..888/` 下既有文件；
  所有新增脚本与报告仅写入 `results/research/issue<new>/`"。
- training: **NONE** — 原句 "严格禁训"。
- 修改范围: 仅 `results/research/issue889/` 的环境规格、复现手册与测试。
- 注: 仓库不存在根级 `papers/` 目录，LaTeX 源码扫描落在 `results/research/issue855..888/` 的实际
  `.tex` 文件上，并在规格中显式记录 `papers_root_present: false`。

## Results

- env_spec_ready=true; issue888 self-test 4 passed; invariants match.
- Scanned 104 training .py + 28 test_scripts + 42 reproduction_scripts; 12 .tex sources.
- Third-party: matplotlib, numpy, pandas, pyarrow, pytest, scipy, sklearn, torch, yaml; torch not installed in the verification interpreter.
- issue855..888 snapshot 576 files, changed_paths=[].
- PYTEST.log: 5 passed.
