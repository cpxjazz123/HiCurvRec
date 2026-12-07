# Issue #884 CONTRACT — final release manifest and index (no training)

- issue: #884 (【图结构监督迭代】终版发布清单与总索引归档, 禁训)
- body sha256: cf1ad9aba5a3f406964c96ef3e547d0d87a91e2c750ef545824f1a55591c1cea
- locked repo SHA: 1b5722b17c1307189ef6e885c9eb6032e8a7f6b5
- INFRA_MODE: **FROZEN** — outputs only under `results/research/issue884/`; no edits to
  `stage2_RQ-VAE/*`, `model/*.py`, `tools/`, `stage3_T5Train/`, `assets/` or `issue855..883`.
- training: **NONE**.

## Acceptance

| id | 判据 | 阈值 | 数据 | 口径 |
|---|---|---|---|---|
| C1 | final manifest over five motif trees + issue855..883 | same suffix/exclusion policy as #880 | worktree | builder |
| C1a | #880 subset unchanged | 379 entries, same hashes, digest b09723bb... | issue880 manifest | subset recompute |
| C1b | issue880..883 key reports/tests in the manifest | present | the files | builder |
| C2 | `ARTIFACT_FINAL_INDEX.md` | links #883/#882/#880/#878 + five R2 ids | the evidence | builder |
| C2b | no abs paths/secrets/IPs in the new entries | zero hits | issue880..883 entries | scan |
| C3 | `test_final_release_index.py` | two builds identical, subset invariant, #883 suite 4 passed, PDF hash unchanged | sources | pytest |

## Scope of changes

Only `results/research/issue884/**`.
