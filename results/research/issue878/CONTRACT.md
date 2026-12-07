# Issue #878 CONTRACT — artifact top-level README (no training)

- issue: #878 (【图结构监督迭代】论文 Artifact 顶层 README 归档, 禁训)
- body sha256: d4e7fb4632c622c42aad048ef333ee2a00d2a74c06a8559e3fea717f5190cdaf
- locked repo SHA: 1b65034ecd024c2f60ddc53d30d690fd36d91c0f
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue878/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..877`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | `README_V23_ARTIFACT.md` (English) | quick-verify command + materials map + five-arm R2 table | issue877/876/875/873/869/868/865/863/860/859 | builder writes only issue878 |
| C1a | quick verification numbers | 11 suites / 41 passed / AE_READY=true | issue877 AE_VERIFY_REPORT.json | exact match |
| C1b | five arms: dir, git SHA, hits@10, R@10, R2 | five rows | issue859 FINAL_AUDIT_INDEX + issue857 MAIN_TABLES | exact match |
| C2 | `test_readme_artifact.py` | all referenced repo paths exist; numbers/SHAs match | the README + sources | pytest, read-only |

## Scope of changes

Only `results/research/issue878/**`.
