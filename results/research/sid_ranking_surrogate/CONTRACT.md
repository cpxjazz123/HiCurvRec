# Issue #1211 Contract — SID Ranking Surrogate Prototype

## Mode and scope

- `INFRA_MODE = FROZEN` (Issue #1211 does not authorize modifying public Infra).
- All new code is isolated under `tools/research/sid_ranking_surrogate/`.
- All evidence is isolated under `results/research/sid_ranking_surrogate/`.
- Public components (`tools/mcp_shared/`, `tools/stage2_runtime/`,
  `tools/stage2_identity/`, `tools/stage3_runtime/`, `assets/manifest.json`,
  Stage3 trainer/beam search, `CLAUDE.md`, Skill files) are read-only and
  fingerprinted in `INFRA_SHA256.txt`.
- No RQ-VAE/T5 GPU training, no model/quantizer modification, no public MCP
  or #1209 gate change, no new Stage3/Stage4 launch.

## Label policy (hard constraint)

Training labels must be identity-bound **T5 validation-split Recall@10**
(`label_kind=validation_recall@10`, `evaluation_split=valid`). Historical
`test_final.json` `test_recall@10` values are recorded only as test artifacts
and are never accepted as labels, tuning targets or candidate-selection input.
If validation labels are missing, mark them missing and report evidence
insufficient instead of substituting test or structural metrics.

## Acceptance checklist mapped to deliverables

| Issue requirement | Deliverable | Status |
|---|---|---|
| Inventory real 2018 SID→T5 artifacts (success and low performers) | `ARTIFACT_INDEX.json` (477 test_final, 441 unique verified SIDs, exclusions, provenance, gate, families) | complete |
| Dataset/split/catalog, family/lineage, SID SHA, checkpoint, protocol/seed, vocab rule, gate, validation label source | `ARTIFACT_INDEX.json`, `GROUPS.json`, `LABEL_STATUS.json` | complete |
| Deduplicate identical SID/repeat runs; identify near-derived versions | exact SHA grouping, prefix-partition hashes, `GROUPS.json` (45 CV groups) | complete |
| Strict label isolation | `models.validate_label_ledger`, tests, empty-label refusal log | complete |
| Feature group A: codebook/discrete structure incl. 4th disambiguation vs quantization layers | 39 structural features, `FEATURES.json`, tests | complete |
| Feature group B: behaviour correlation with frozen train interactions | 9 behaviour features, fixed support/control pair context | complete |
| Feature group C: train-internal sequence predictability | 15 sequence features, fixed fit/holdout transitions | complete |
| Codeword-permutation invariance | random per-layer bijection test + tie-invariant prediction sentinel | complete |
| Models: single-metric, Ridge regression, logistic pairwise ranking, tie/near-tie handling, balanced pair cap | `models.py`, synthetic fixture demo, tests | executable complete; real-data fit blocked by 0 labels |
| Hard-sample learning using training-fold OOF only | grouped-CV inner OOF hard-pair weighting; fixture comparison + test | executable complete; real labels missing |
| Strict grouped evaluation (leave-family-out / grouped CV, fit inside fold) | `grouped_folds`, `grouped_cv_evaluate`, tests | executable complete; real evaluation not claimable |
| Offline budget replay (fixed pool/initial/budget, no peeking) | `replay.py`, fixture replay + tests | executable complete; real replay not claimable |
| Feature building / training / inference CLI | `python3 -m tools.research.sid_ranking_surrogate.cli` | complete |
| New-SID scoring example without T5 training | `SCORE_EXAMPLE.json`, command in `REPORT.md` | complete |
| Unit tests | `tools/research/sid_ranking_surrogate/tests/` | complete |
| REPORT.md incl. timings, memory, negative/insufficient evidence, requested new-label candidate/budget list | `REPORT.md`, `VALIDATION_LABEL_CANDIDATES.json` | complete |

## Forbidden actions

- No new GPU RQ-VAE/T5 training or checkpoint evaluation in this issue.
- No test_final metric substitution for validation labels.
- No arm name / issue / commit / date features.
- No modification of public runtime, gate, assets or Skill/CLAUDE.md.
