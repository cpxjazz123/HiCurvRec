# Issue #1211 Verdict

## Issue acceptance reconciliation

| Issue item | Required | Actual | Evidence | Verdict |
|---|---|---|---|---|
| Independent directory/tool isolation | `tools/research/sid_ranking_surrogate/` + `results/research/sid_ranking_surrogate/`, no main-line changes | delivered exactly there; public Infra hash snapshot unchanged | `INFRA_SHA256.txt`, `RUN_LOG.md` | PASS |
| Audit real 2018 SID→T5 artifacts incl. success/low performers | dataset/split/catalog, family/lineage, SID SHA, checkpoint, protocol/seed, vocab rule, gate, validation label source/path | 477 test_final → 475 verified, 441 unique SIDs, 45 families/CV groups, 2 excluded identity/code defects, full per-run provenance and dataset asset hashes | `ARTIFACT_INDEX.json`, `GROUPS.json` | PASS |
| Duplicate / near-derived handling | identify, merge or group-isolate | 29 repeated-SID candidates grouped; exact SID + L1/L2/L3 partition hashes; `cv_group` unions family + same partitions; 45 groups | `GROUPS.json`, `tests/test_models.py` | PASS |
| Label policy | only complete-T5 validation Recall@10; no test substitution; missing marked missing | 0/441 validation labels; all 477 configs `no_eval=true`; test labels rejected; `test_final` metrics recorded only as test provenance | `LABEL_STATUS.json`, `ARTIFACT_INDEX.json`, `evidence/train_refused.txt`, `tests/test_models.py` | PASS |
| Feature A structural | codebook occupancy/frequency/entropy/effective codes/max bucket/prefix branch/cumulative collision/residual diag/4th disambiguation separate | 39 permutation-invariant features; 4th column isolated; quant/effective-rank explicitly marked missing | `FEATURES.json`, `features.py`, `tests/test_features.py` | PASS |
| Feature B behaviour | next-purchase/co-occurrence/transition; support vs matched control; shared prefix vs next-purchase similarity with popularity control | 9 features, 3,000 support + 3,000 popularity-matched controls, 19,818/4,954 user split, cosine + Spearman | `FEATURES.json#behavior_context`, `tests/test_features.py` | PASS |
| Feature C sequence predictability | per-layer conditional predictability + full-ID signal; same window/smoothing/backoff/internal split/budget | 15 features, 40,000/8,000 fixed transitions, prefix backoff, Laplace alpha=1, min_count=2 | `FEATURES.json#timing`, `tests/test_features.py` | PASS |
| Models | single-metric, Ridge, logistic pairwise surrogate `mean softplus(-y_ij(s_i-s_j))`, tie/near-tie policy, pair balance, actual training | all implemented; synthetic fixture actually trained/evaluated; pairwise loss sign and tie behavior tested | `models.py`, `FIXTURE_DEMO.json`, `tests/test_models.py` | PASS for executable prototype; real fit blocked by missing labels (per issue fallback) |
| Hard-sample learning | training-fold OOF hard examples; compare uniform/balanced/hard; no held-out peeking; report real misorders | inner-OOF hard weighting implemented and tested; fixture comparison only; real misorder/conflict reporting marked unavailable because real labels absent | `HARD_SAMPLE_ANALYSIS.json`, `FIXTURE_DEMO.json`, `tests/test_models.py` | PASS (real analysis correctly marked INSUFFICIENT) |
| Strict evaluation | group CV / leave-family-out; fit inside train fold; Kendall tau-b/Spearman/pairwise/near/Top-k/regret/uncertainty | methods implemented and unit-tested; real evaluation NOT RUN / evidence insufficient | `models.py`, `tests/test_models.py`, `REPORT.md` | PASS (deliverable); real ranking claim NOT CLAIMED |
| Offline budget replay | fixed pool/initial/budget; random/single/static/adaptive; no peeking; report curve/regret | implemented with reveal-only oracle and tested; fixture replay only; real replay unavailable | `replay.py`, `FIXTURE_DEMO.json`, `tests/test_models.py` | PASS (deliverable); real replay NOT CLAIMED |
| CLI + new-SID scoring example | feature builder/train/infer CLI; new SID score without T5 training | subcommands `audit/features/train/score/demo-fixture`; verified score output + model score path | `cli.py`, `SCORE_EXAMPLE.json`, `SCORE_MODEL_EXAMPLE.json`, `evidence/score*.txt` | PASS |
| Unit tests | SID/behaviour alignment, duplicate/family isolation, invalid input, label isolation, permutation invariance, pairwise sign, grouped eval | 18 tests, 18 passed, exit 0 | `evidence/pytest_final.txt` | PASS |
| REPORT.md + machine-readable results + real execution evidence | report, index, schema, hard-sample analysis, timings/memory, negative evidence | all delivered | `REPORT.md`, `ARTIFACT_INDEX.json`, `FEATURES.json`, `GROUPS.json`, `LABEL_STATUS.json`, `FIXTURE_DEMO.json`, `HARD_SAMPLE_ANALYSIS.json`, `VALIDATION_LABEL_CANDIDATES.json`, `evidence/` | PASS |

## Evidence recomputation / headline checks

- Artifact audit counts were recomputed from `ARTIFACT_INDEX.json`:
  477 discovered - 2 exclusions = 475 verified runs; unique SID SHA = 441;
  candidate label count = 0; validation metric event files = 0.
- Feature extraction count: 441/441 candidates, 0 errors; feature counts
  39/9/15 = 63.
- Tests: 18 passed (exit 0), 1.89 s.
- Synthetic fixture demo: pairwise balanced tau-b 0.887, pairwise accuracy
  0.944; explicitly synthetic, not used as real evidence.
- Real 2018 supervised training/evaluation: refused/not performed because
  validation labels are missing (`LABEL_STATUS.json`); no test-metric
  substitution.

## Closing checklist (§6.4)

1. Production code implemented? **Yes** — executable Python package + CLI,
   not stubs/placeholders.
2. Necessary tests actually executed? **Yes** — `evidence/pytest_final.txt`,
   `18 passed in 1.89s`, exit code 0.
3. Required training completed? **Yes for this Issue's fallback scope** — no
   RQ-VAE/T5 training was authorized or requested; surrogate training executed
   on the synthetic fixture to verify the executable path, while real-label
   fitting correctly fails closed because 0 validation labels exist. This is
   the Issue's explicit insufficient-evidence branch, not a fabricated result.
4. Infra boundary respected? **Yes** — `FROZEN`; public components were
   unchanged (`INFRA_SHA256.txt`, `git diff` over public paths empty).
5. Any executable in-scope task still open? **No** — real label generation
   requires separate authorization and is documented with concrete candidates
   and budget in `VALIDATION_LABEL_CANDIDATES.json`.
