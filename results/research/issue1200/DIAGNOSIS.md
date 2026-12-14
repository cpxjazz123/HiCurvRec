# Issue #1200 diagnosis

## Observed problems

1. At `HEAD=29e1cd7dd8` the candidate curvature used
   `2*T/max + S/max` (and skipped zero-degree edges).  On a C4 this produced
   `0.5`, while the reference/balanced formula gives `0`.
2. The builder at `HEAD=29e1cd7dd8` loaded the full behavior graph via
   `GC.load_adjacency()`, so the final `last -> target` evaluation edges were
   available to composition.
3. Tests asserted only the sign of curvature and synthetic metadata weights;
   the mutated candidate could pass without exact truth or real sparse-matrix
   assertions.
4. #1199 changed mechanism/tests without adding their hashes to the receipt;
   #1197's close comment recorded `34.22s` while its canonical log recorded
   `8.93s`.

## Root causes

- H1 (formula transcription): **SUPPORTED**.  The committed candidate and the
  reference differ on C4 by exactly `0.5`; replacing the term with
  `(2/q)*(s1+s2-1)+(1/p)*s1` removes the discrepancy.
- H2 (construction leakage): **SUPPORTED**.  The builder's full-graph load
  makes evaluation edges part of composition; rebuilding from pre-last-two
  train rows and removing every evaluation key makes the check executable.
- H3 (test weakness): **SUPPORTED**.  Exact truth values and real matrix
  assertions were absent; they are now explicit and host-gated.
- H4 (receipt drift): **SUPPORTED**.  Source hashes and durations were not
  derived from the current canonical run.

## Evidence

- `git show 29e1cd7dd8:stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq/balanced_fallback.py`
  contains `2.0 * triangles / denom + four_cycles / denom`.
- `build_issue1196.txt` and `groups_stats.json` in this directory record the
  rebuilt train-only construction, evaluation exclusion, and exact group
  counts.
- `pytest_full.txt`, `pytest_reference.txt`, and `no_host_assets.txt` record
  the executed tests and exit codes.

## Six pre-training questions

This issue is explicitly **no-training**; no Stage2 admission is requested.
1. Problem: exact formula/construction/test/receipt mismatch.
2. Evidence: old candidate C4 `0.5`; full-graph builder; weak assertions.
3. Fix: formula transcription, train-only construction, exact tests, receipts.
4. Difference: fixes the *measurement and isolation* defects, not a new loss.
5. Metric: exact truth values, zero eval-key intersection, matching group
   matrices, receipt verification.
6. If still failing: the failing invariant identifies whether the defect is
   formula, split, test, or evidence, and is recorded as a new hypothesis.
