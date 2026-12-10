# Issue #1035 verdict

**BLOCKED — the specified CANP mechanism is provably identity on 3 of 5 candidates.**

Implementation and all unit/smoke checks pass, but the target-level acceptance
("mechanism non-degenerate on 5 motifs") fails: because every Phase 1 builder
re-normalises by degree, `A' = D_p A D_p` cancels exactly, and m3/wedge/m4 targets
are bitwise identical to the Phase 1 builder output (`Procrustes = 0.0`). Only ffl
and recip change.

Closing this as PASS would be fabrication. The issue is left open with the proof,
implementation, tests, and a concrete minimal correction
(`S' = D_p S D_p` on the normalised operator) for an owner-approved follow-up.
