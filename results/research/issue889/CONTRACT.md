# Issue #889 CONTRACT — reproducible environment spec (no training)

- issue: #889 (【图结构监督迭代】可复现环境依赖清单与 issue888 复验归档, 禁训)
- body sha256: 8c6304f2f2311239b2ccab27658248bf262c9e5f4d56f4784e6553e434e4e5c1
- locked repo SHA: e3f1e3786f9200cf5ba7089f6bd3a897fbdb7102
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue889/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..888`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | re-run issue888 self-test | 4 passed | issue888/test_badge_evaluation.py | pytest subprocess |
| C1a | post-commit invariants | PDF 4c129a50..., 422 digest 6bc8d285..., archive 84a39626..., AE_BADGES_READY | evidence | re-hash |
| C2 | AST/import spec | third-party + stdlib + local per role | motif trees + issue855..888 .py | ast module |
| C2a | LaTeX packages | parsed from the actual .tex sources | issue855..888 | regex |
| C2b | zero abs paths/secrets/IPs | spec JSON + playbook MD | the texts | scan |
| C3 | issue855..888 zero tampering | changed_paths == [] | snapshot | runner |
| C3b | test_env_repro_spec.py | all checks pass | evidence | pytest |

## Scope of changes

Only `results/research/issue889/**`.
