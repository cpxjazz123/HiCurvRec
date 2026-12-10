# Issue #1025 report — Phase 4 first segment (implementation + diagnosis, no training)

## What was built
Five candidates `TIGER_2018_graph{motif}_geokernel_phase4_spectrum_rq` copied from
the Phase 1 baselines (wedge/m4/m3/ffl from `graphcoord/`, recip from
`TIGER_2018_graphrecip_k64_base_rq`). Each adds one module
`geokernel_phase4_spectrum.py`:

- `g=0`: loads the Phase 1 frozen target and returns arrays + `content_digest`
  bitwise (verified by tests, all five digests match).
- `g>0`: `T_new = P_top·T0 + (I − P_top)·Tk`, where `P_top` is the fixed top-8
  left singular subspace of `T0` and `Tk` is the same-target v23 kernel target.
  `valid` is forced to the Phase 1 mask; the deviation is recorded.
- No motif branch, no dual kernel, no curriculum, no lookup.

`Tk` inputs under `results/research/issue1025/*_tk.npz` were built once from the
Phase 3 modules at `gain=0.01` (read-only reference; recip reuses #1017's
deterministic propack target).

## Verification
| candidate | tests | DDP gloo 4-rank | CUDA | guard | model diff |
|---|---|---|---|---|---|
| wedge | 41 passed | rc=0 | OK | 8 passed | zero |
| m4 | 43 passed | rc=0 | OK | 8 passed | zero |
| m3 | 46 passed | rc=0 | OK | 8 passed | zero |
| recip | 69 passed | rc=0 | OK | 8 passed | zero |
| ffl | 41 passed | rc=0 | OK | 8 passed | zero |

Note: the earliest suite run aborted at collection because the copied trainer
guard still only allowed the Phase 1 arm name; the guard was updated to the new
arm and every suite then passed. This is test-path plumbing only.

`gradcheck`/zero-weight/same-degree/mutation coverage comes from the copied
Phase 1 suites (`test_graphcoord_grad.py`, `test_graphcoord_mutation.py`,
`test_graphwedge|graphm4|graphm3|graphrecip|graphffl.py`), which are part of the
counts above.

## Target statistics
See `DIAGNOSIS.md`: top-8 energy 0.280–0.667; Procrustes vs Phase 1
0.0419–1.3832; vs v23 0.0004–0.1984. ffl is the outlier in both (its `Tk` drops
549 valid rows, forced back to the Phase 1 mask).

## Boundaries
No Stage2, SID export/admission, Stage3 or Stage4 was run; no model trained. No
closed candidate's file was copied. No mechanism/hyperparameter/protocol/eval
change beyond the candidate-local target geometry.
