# Issue #891 CONTRACT — AE master runner, 30 suites (no training)

- issue: #891 (【图结构监督迭代】全系列 30 套件统一只读执行器归档, 禁训)
- body sha256: e6740cee37b465db07c6f42af3cee0ad205733fa631504da0c3d859698bcdfd2
- locked repo SHA: ed3bbfedf25c2188d9a430e8539c2fc1c6439813
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue891/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..890`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | re-run issue890 self-test | 4 passed | issue890/test_ae_suite_catalog.py | pytest subprocess |
| C2 | single entry runs all test_*.py under issue855..890 | 30 suites / 120 tests / 120 passed, 0 failed/skipped | the 30 files | pytest + JUnit |
| C2a | PDF restored after the issue875 suite | 4c129a50... | snapshot | runner |
| C2b | invariants after restore | 422 digest 6bc8d285..., archive 84a39626... | manifests | re-hash |
| C3 | issue855..890 zero tampering | changed_paths == [] (changed files restored, new build artifacts removed) | snapshot | runner |
| C3b | test_ae_master_runner.py | all checks pass | evidence | pytest |

## Scope of changes

Only `results/research/issue891/**`.
