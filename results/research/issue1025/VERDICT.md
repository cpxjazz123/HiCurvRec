# Issue #1025 verdict

PASS for the first-segment scope: five candidates, `g=0` bitwise equal to Phase 1
(all five digests), `g>0` finite with the Phase 1 valid mask, fixed top-8
projection with no motif branch, and full test/DDP/CUDA/guard coverage.

Caveats recorded, not hidden:
- ffl `Tk` replaces 549 Phase 1 valid rows; the candidate keeps the Phase 1 mask
  and records `valid_mask_forced`/`tk_valid_dropped`.
- ffl Procrustes vs Phase 1 is 1.3832, so the spectral split does not preserve
  its dominant subspace as well as on the other four.

No training was run; Phase 4 second segment is not authorised by this issue.
