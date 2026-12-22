# Issue #1211 Run Log

- Date: 2026-12-22
- `INFRA_MODE`: `FROZEN` (Issue does not authorize public Infra work; no GPU
  RQ-VAE/T5 training/evaluation was started).
- Repository root discovery: `results/` + `stage2_RQ-VAE/`.
- Public Infra snapshot: `INFRA_SHA256.txt`; `git diff --name-only HEAD --`
  over `tools/mcp_shared`, `tools/stage2_runtime`, `tools/stage2_identity`,
  `tools/stage3_runtime`, `assets/manifest.json`, Stage3 trainer/beam search,
  `CLAUDE.md`, Skill file returned empty.

## Commands and evidence (all logs include exit code)

| # | Command | Exit | Evidence / result |
|---|---|---|---|
| 1 | `python3 -m pytest tools/research/sid_ranking_surrogate/tests -q` (initial development) | varying during TDD; final 0 | 18 passed in 1.89 s -> `evidence/pytest_final.txt` |
| 2 | `python3 -m tools.research.sid_ranking_surrogate.cli audit --out results/research/sid_ranking_surrogate/ARTIFACT_INDEX.json` | 0 | 477 test_final, 475 verified runs, 441 unique SIDs, 2 exclusions, 0 validation labels; 17.9 s CLI / 21.3 s wall, 858 MB; `evidence/audit.txt` |
| 3 | `python3 -m tools.research.sid_ranking_surrogate.cli features --artifacts ... --out .../FEATURES.json` | 0 | 441/441 candidates, 63 features (39 structural, 9 behaviour, 15 sequence), 31.87 s, mean 0.070 s/SID, peak 841 MB; `evidence/features.txt` |
| 4 | `python3 -m tools.research.sid_ranking_surrogate.cli demo-fixture --features ... --out-dir ...` | 0 | synthetic fixture only (40 candidates, 10 families, 63 features): 1.57 s, 866 MB; pairwise OOF tau-b 0.887, accuracy 0.944; replay + model written; `evidence/fixture_demo.txt` |
| 5 | `python3 -m tools.research.sid_ranking_surrogate.cli train --features ... --labels LABEL_STATUS.json --out-dir .../real_training_refused` | 3 | fail-closed `LABEL_LEAKAGE_REJECTED: label ledger is empty`; `evidence/train_refused.txt` |
| 6 | `python3 -m tools.research.sid_ranking_surrogate.cli score --sid-file .../TIGER_2018_letter4_rq/item_sids.json --metric beh_prefix_lift_abs --out .../SCORE_EXAMPLE.json` | 0 | extraction 1.709 s, scoring 1.7e-5 s, peak 857 MB; `evidence/score_example.txt` |
| 7 | `python3 -m tools.research.sid_ranking_surrogate.cli score ... --model .../fixture_demo_model.json --out .../SCORE_MODEL_EXAMPLE.json` | 0 | model loading/scoring path verified with fixture weights only; extraction 0.597 s, scoring 8.4e-5 s; `evidence/score_model_example.txt` |
| 8 | Public Infra checksum snapshot + diff check | 0 | `INFRA_SHA256.txt`, 106 files; no public-path diff |

## Timing summary

- Audit: 17.9 s CLI (21.3 s process wall)
- Feature extraction: 31.87 s, 441 SIDs
- Fixture training/eval/replay: 1.57 s
- Single-SID extraction + score: ~1.7 s + negligible scoring (context
  construction is in-process repeated by the CLI; a service can reuse context)
- Unit tests: 1.89 s

## Notes

- No `/tmp` artifacts were used.
- All generated evidence lives under `results/research/sid_ranking_surrogate/`;
  all code lives under `tools/research/sid_ranking_surrogate/`.
- The only existing issue1210 modified/untracked files (`RUN_LOG.md`,
  `results/research/issue1210/stage4/`) were left untouched and are not part
  of this Issue's commit.
