# Issue #878 RUN_LOG — artifact top-level README (no training)

- issue: #878 【图结构监督迭代】论文 Artifact 顶层 README 归档(禁训):汇总 AE 验收入口、6 页 PDF 与五模体
  R2 索引(README_V23_ARTIFACT)
- issue body sha256: `d4e7fb4632c622c42aad048ef333ee2a00d2a74c06a8559e3fea717f5190cdaf`
- locked repo SHA: `1b65034ecd024c2f60ddc53d30d690fd36d91c0f`
- INFRA_MODE: **FROZEN** — 原句 "所有产出仅写入 `results/research/issue<编号>/`"、"严禁修改任何既有
  `stage2_RQ-VAE/*`、`model/*.py`、`tools/`、`stage3_T5Train/`、`assets/`" 与 "不改动既有代码树与
  `issue855..877` 文件"。
- training: **NONE** — 原句 "绝对禁训"。
- 修改范围: 仅 `results/research/issue878/` 的 README、生成脚本与测试;不重跑任何计算证据。

## Results

- README_V23_ARTIFACT.md: sha256 `2f9ecf6c3f33b027c26b4e36a1d051d3789d082edc20349348854b75f992f153`.
- Five arms (wedge/m4/m3/recip/ffl) with R2 428/425/431/432/433; mean 2,372.80, best 2,497.
- PYTEST.log: 4 passed (paths, quick-verify numbers, arm table, English-only).
