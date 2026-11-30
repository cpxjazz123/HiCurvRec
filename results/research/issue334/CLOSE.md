# Issue #334 — CLOSED (owner stop, 2026-11-30)

## State at closure

* The soft-mix mechanism was implemented: at the 925 divergent slots the two candidates (the #304
  unweighted and the #330 weighted) share the position's positive weight 50/50 via a deterministic
  per-row average of the two unit-position branch losses with the same negatives (never a joint
  softmax); endpoint trees (MIX_WEIGHT 0/1) were created for the unweighted/weighted comparison.
* **Long-term framework fix landed** (owner-approved): the branch unit loss had a legacy
  `[B,B,8]` cross-batch broadcast (`cdist(anchor[B,D], candidates[B,8,D])`) and the positive slice
  on the wrong axis. It is now the per-row `cdist(anchor[:,None,:], candidates).squeeze(1)` →
  `[B,8]` with the positive slice on the candidate axis, blended per row for the mix. A regression
  test (`tests/test_branch_per_row.py`) was red on the legacy formula (4.5319 vs the per-row
  2.7853) and is green after the fix (within 1e-4) with a cross-row isolation check.
  Side effect: the Stage2 wall clock fell from 70.1 s to 44.8 s per 1000 epochs (the quadratic
  term removed).
* All prior branch arms (S1/S2/brW/brR/brR2/... and the #330-#333 campaigns) were trained with the
  legacy formula; their recorded SIDs and downstream results stand as measured.
* Fixed-formula Stage2 results: brMIX (seed 42) collision 0.052610, 44.8 s; brMIX43 (seed 43)
  collision 0.057448, 46.8 s. The endpoint controls (mixU/mixU43/mixWt/mixWt43) were started but
  stopped; no Stage3 runs were made for the fixed arms.

## Closure

The owner stopped this line of work before the fixed-formula Stage3 campaign; the issue is closed
without a downstream verdict. The mechanism implementation, the endpoint trees and the branch
per-row fix with its regression test remain in the repository.
