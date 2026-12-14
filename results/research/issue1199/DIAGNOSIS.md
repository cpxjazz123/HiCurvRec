# Issue #1199 diagnosis

## INFRA_MODE

`FROZEN`.  The issue authorizes only the #1196 mechanism, its tests, and the
#1197 test/receipt alignment.  It does not authorize public Infra changes.

## Observed defects

1. **Support and offline recovery shared the same held-out rows.**  The first
   #1196 implementation rebuilt the full train graph, selected support from
   `train.parquet` rows at `row % 5 == 0`, and evaluated recovery on the same
   transition keys.  The graph also contained those rows' `last -> target`
   edges.  This is not an independent held-out evaluation.
2. **Zero-support edges were ranked and could be selected.**  The old rank
   function assigned missing support a score of `0` and did not filter
   `support > 0`; when fewer than `BACKFILL_EDGES` candidates existed it could
   still fill the quota.
3. **The `k = 0` unit test was vacuous.**  Its synthetic graph was entirely
   four-cycles and its `filtered_edges` set was empty, so `k = 0` was the only
   possible result and `assert k >= 0` proved nothing.
4. **#1197's module-level `skipif` suppressed synthetic tests** and the trainer
   label remained `square_motif_spectral_coordinate`; its receipt hashed the
   pre-#1196 `.gitignore`.

## Competing hypotheses and resolution

- H1: the split is only a naming issue; full graph and same held-out rows are
  sufficient.  **Refuted** by the shared transition keys and graph edges:
  old graph included the evaluation `last -> target` edges.
- H2: zero-support filling is only a diagnostic display issue.  **Refuted**
  by the rank/filter code path and the absent positive-support assertion.
- H3: a construction-only graph plus disjoint row slices cannot produce a
  non-empty candidate set.  **Refuted** on the frozen train data: k=5 positive
  support candidates exist after filtering.
- H4: #1197's synthetic tests genuinely need host assets.  **Refuted**:
  `test_fulldiff.py` synthetic graph tests run with host assets absent.

## Corrected construction

- Construction: `train.parquet` rows before each user's last two rows.
- Support: penultimate row's `last -> target` transition.
- Evaluation: final row's `last -> target` transition.  Any evaluation edge
  present in the construction graph is removed before offline recovery.
- Support and evaluation keys are globally disjoint; validation and test files
  are never read.
- Candidate selection requires `support > 0`; `k` is the actual available
  positive-support low-curvature count, never padded.
