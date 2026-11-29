# Issue #315 — RUN_LOG

## Freeze (2026-11-30)

* issue: #315; body sha (see ISSUE_BODY.md); read-only diagnostics; no training, no Stage3.
* Part A — auxiliary heads (#312 auxC `stage2_35729a25…`, #314 auxS `stage2_9d8d038e…`): held-out
  valid pairs; given the true L1 and the legal code boundary; compare the head's L2 ranking under
  (a) the real history representation, (b) a within-stratum permuted representation
  (stratum = target L1 × history length × support conditions; fixed seed 42), and (c) the
  no-history reference = the training set's P(L2 | L1) frequency (majority L2 per L1).
  First reproduce the published Top-1 0.23102697.
* Part B — Stage3 checkpoints (beh/dcb68899 and brLH_rq): the same test population, the true L1
  condition and the original legal code boundary; verify the archived per-sample predictions, then
  compare the conditional L2 retention under the real vs the matched permuted input (the donor's
  full input, same target-L1 and history-length stratum, fixed seed; same test split only).
  The permutation results are separate diagnostics and never enter the standard R@10.
* Identity/reproduction: the SIDs and checkpoints bound by the run ids; the aux heads' hashes.
