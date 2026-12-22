## Issue #1211 completed — prototype + artifact audit, real-data ranking evidence insufficient

**Commit:** `259da7ae9a66f25f4fcfb6ec260430baacee2bb5` (pushed to `main`; local/remote SHA matched).

### Delivered

- Code: `tools/research/sid_ranking_surrogate/` (isolated; `INFRA_MODE=FROZEN`, public Infra unchanged).
- Evidence/report: `results/research/sid_ranking_surrogate/REPORT.md`, `VERDICT.md`, `RUN_LOG.md`, `DIAGNOSIS.md`, `HYPOTHESES.json`.
- Artifact audit: `ARTIFACT_INDEX.json` — 477 2018 `test_final.json` runs found, 475 verified, 441 unique verified SID SHA-256, 2 excluded (illegal layer-1 code 311; SID hash mismatch), 45 families/CV groups, full checkpoint/vocab/protocol/gate provenance.
- Label audit: **0 / 441 candidates have an identity-bound T5 validation-split Recall@10 label**; all 477 2018 Stage3 runs used `no_eval=true`, validation metric events = 0. The only validation records found are four `Amazon_2023_Instruments` rows in `results/research/issue262/MATRIX.json` (unusable for 2018). Historical `test_final` test Recall@10 was **not** used as a label, tuning target or candidate selector; `train` fails closed with exit 3 against the empty ledger (`evidence/train_refused.txt`).
- Features computed for 441/441 real SIDs: 63 features = 39 structural (separates 4th disambiguation column from quantization layers), 9 behaviour (3,000 support + 3,000 popularity-matched controls; train-only fixed split), 15 sequence predictability (fixed 40k/8k train-internal transitions, prefix backoff, Laplace smoothing; ties fail permutation-invariant prediction). 31.87 s total, 0.070 s/SID mean, 841 MB RSS (`FEATURES.json`, `evidence/features.txt`).
- Executable models/CLI/tests: single-metric baselines, Ridge, logistic pairwise ranking surrogate `mean softplus(-y_ij(s_i-s_j))`, tie/near-tie policy, balanced pair cap, training-fold-OOF hard-pair weighting, grouped CV, offline label-budget replay, `audit/features/train/score/demo-fixture` CLI. **18 tests pass** (`evidence/pytest_final.txt`, exit 0).
- New-SID scoring example without T5 training: `SCORE_EXAMPLE.json` (`beh_prefix_lift_abs` score 0.242); model-loading path verified with clearly marked fixture-only weights (`SCORE_MODEL_EXAMPLE.json`).
- Synthetic fixture demo (`FIXTURE_DEMO.json`, explicitly `synthetic_pipeline_fixture_not_real_T5_labels`) proves the executable training/eval/replay path (pairwise OOF tau-b 0.887, accuracy 0.944); not claimed as real T5 evidence.
- Requested next step if real labels are desired: `VALIDATION_LABEL_CANDIDATES.json` lists 136 strict-protocol + gate-pass candidates across 13 families (all 136 existing Stage3 checkpoints), with a proposed 27-candidate first batch and inference-only budget suggestion (requires separate authorization, no training).

### Issue policy outcome

Per Issue #1211's insufficient-evidence clause: data audit + runnable prototype delivered and the absence of trusted validation labels is explicitly reported; no real-data model weights or real ranking generalization are claimed, and test metrics were not substituted.
