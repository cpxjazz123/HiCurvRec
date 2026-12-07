# Issue #890 CONTRACT — AE suite catalog and handoff (no training)

- issue: #890 (【图结构监督迭代】AE 审稿人一键交接指南与全套件目录归档, 禁训)
- body sha256: 60a33ec9a410ac56bb516c375e111c31cbf810e7b33c6bb82f502518851e1a2d
- locked repo SHA: f60941ce434b6f8b7f2d4c79350f8b6884c47dc3
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue890/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..889`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | re-run issue889 self-test | 5 passed | issue889/test_env_repro_spec.py | pytest subprocess |
| C1a | invariants | PDF 4c129a50..., 422 digest 6bc8d285..., archive 84a39626..., ENV spec consistent | issue889 spec | re-hash |
| C2 | chain issue886..889 | 4+4+4+5 passed; upstream closure 19 suites/75 tests | the four test files + issue886 report | pytest subprocess |
| C2a | catalog covers issue855..889 | 23 suites / 92 tests | all test_*.py | scan |
| C2b | handoff MD | clean of abs paths/secrets/private IPs | the text | scan |
| C3 | zero tampering | changed_paths == [] | snapshot | runner |
| C3b | test_ae_suite_catalog.py | all checks pass | evidence | pytest |

## Scope of changes

Only `results/research/issue890/**`.
