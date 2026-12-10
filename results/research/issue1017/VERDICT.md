# Verdict

PASS for the issue #1017 repair scope.

- recip `g>0` is deterministic rank-32 (`propack`), with a dense valid-submatrix
  fallback. No `unsupported`/four-motif fallback is needed.
- All five candidates retain bitwise `g=0` equality with Phase 1 (arrays and
  `content_digest`), verified by their test suites.
- The capacity-aware L1 guard is present and tested in all five candidates.
- 48/50/53/54/48 tests pass; four-rank CPU gloo DDP and single-card CUDA smoke
  pass for all five; `model/*.py` zero diff.
- No training and no Stage2/SID/Stage3/Stage4 command was run.
