# Diagnosis — Issue #1211 label availability and prototype scope

## Core observation

The independent prototype can be built and executed on CPU, but real supervised
surrogate evaluation for Amazon 2018 Instruments cannot be performed because
the historical Stage3 artifact set contains **zero** identity-bound T5
validation-split Recall@10 labels.

## Competing explanations

| ID | Hypothesis | Evidence | Status |
|---|---|---|---|
| H1 | Historical 2018 Stage3 protocol ran with `no_eval=True` and persisted only test metrics in `test_final.json`; no validation label exists. | 477/477 2018 `test_final.json` have `stage3_input_config.no_eval=true`; `test_final_key_names` has `test_recall@5/10` and no validation metric keys; 477 adjacent `training_metrics.jsonl` scans found no validation metric events. `ARTIFACT_INDEX.json` summary: `n_candidates_with_validation_label=0`. | SUPPORTED |
| H2 | Trustworthy validation records exist somewhere in historical research outputs and were missed. | The only identity-bound T5 validation records found are four rows in `results/research/issue262/MATRIX.json`; they are `Amazon_2023_Instruments` arms (#252/#256), not 2018 and forbidden as 2018 evidence by CLAUDE.md §19g. `results/research/issue258/validation/` contains Stage2 diagnostic validation, not T5 Recall@10. | REFUTED for 2018 |
| H3 | `test_final` `test_recall@10` can stand in as the surrogate label. | Directly forbidden by the Issue and CLAUDE.md: test metrics are not validation labels and may not be used for training/tuning. The ledger validator rejects `label_kind=test_recall@10`. | REFUTED (policy) |
| H4 | All required feature groups A/B/C can be computed from exported SID tables + frozen train interactions on CPU, permutation-invariantly, without reading valid/test. | 441 verified SID candidates processed in 31.25 s, 63 features; permutation invariance and malformed-input tests pass; source sequence builder reads only `train.parquet`. | SUPPORTED |
| H5 | The executable training/evaluation/replay path can actually fit a logistic pairwise ranking surrogate and grouped-CV evaluate it. | Synthetic fixture demo only (40 candidates, 10 groups, 63 features): pairwise OOF tau-b 0.887, pairwise accuracy 0.944; hard variant near-pair accuracy 0.592 vs uniform 0.579; 17 unit tests pass. Clearly marked synthetic, not T5 evidence. | SUPPORTED for executable path; NOT evidence about real SID ranking |
| H6 | The surrogate ranks real 2018 SIDs consistently with real T5 validation Recall@10. | No validation labels exist; real grouped evaluation and offline replay are `UNAVAILABLE`. | UNTESTED |

## Six pre-training questions

Formal Stage2/Stage3 mechanism admission is not in scope: Issue #1211
explicitly forbids new RQ-VAE/T5 training. For completeness:

1. **Problem to solve:** build and validate a lightweight SID ranking surrogate
   prototype against real T5 validation Recall@10.
2. **Evidence for the root cause:** all 477 historical 2018 Stage3 runs used
   `no_eval=True`; only test metrics were saved; no validation metric events
   exist in adjacent training logs.
3. **How the mechanism addresses it:** feature builders A/B/C and the ranking
   surrogate are implemented and executable; the only missing input is trusted
   supervision.
4. **Substantive difference from prior attempts:** this is an isolated CPU
   prototype, not a new Stage2 mechanism; no test metric is used as a proxy.
5. **Success metric:** grouped-CV ranking metrics (Kendall tau-b, pairwise
   accuracy including near pairs, top-1 regret) on real validation labels.
   Evaluation is correctly marked **not run / evidence insufficient**.
6. **Knowledge if it fails:** would distinguish feature adequacy from label
   noise; cannot be answered until validation labels are authorized.

## Minimum next step requiring separate authorization

Evaluate existing checkpoints on `valid.parquet` (inference only) for a
deterministic subset of the 136 strict-protocol/gate-pass candidates across 13
families; a proposed 27-candidate first batch (up to 3 per family, sorted by
SID SHA, never selected using test metrics) and all checkpoint paths are listed
in `VALIDATION_LABEL_CANDIDATES.json`.
