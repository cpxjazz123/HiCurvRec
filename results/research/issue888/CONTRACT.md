# Issue #888 CONTRACT — ACM AE badge evaluation (no training)

- issue: #888 (【图结构监督迭代】ACM AE 三项徽章自评与 issue887 复验归档, 禁训)
- body sha256: 40159560beba9b53971017e095f1533036bde35c4afd2b5d37a0dd93788d3c27
- locked repo SHA: 484e21a584200a62fd9d5f7a40d46d7c9f3bf874
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue888/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..887`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | re-run issue887 self-test | 4 passed | issue887/test_release_tag_readiness.py | pytest subprocess |
| C1a | post-commit invariants | PDF 4c129a50..., 422 digest 6bc8d285..., archive 84a39626..., RELEASE_TAG_READY | evidence files | re-hash |
| C2 | ACM badges Available/Functional/Reusable | all status PASS | #875/#878/#880/#884/#881/#885/#883/#886/#887 | evidence mapping |
| C2a | CITATION_V23.cff | no abs paths/secrets, valid draft keys | the file | scan |
| C3 | issue855..887 zero tampering | changed_paths == [] | snapshot before/after | runner |
| C3b | test_badge_evaluation.py | all checks pass | evidence | pytest |

## Scope of changes

Only `results/research/issue888/**`.
