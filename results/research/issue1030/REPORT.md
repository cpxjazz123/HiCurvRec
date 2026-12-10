# Issue #1030 report — Phase 5 first segment (implementation + diagnosis, no training)

## Implemented
Five candidates `TIGER_2018_graph{motif}_geokernel_phase5_degen_rq` copied from the
Phase 1 baselines. Each adds `geokernel_phase5_degen.py`:

- `g=0`: frozen Phase 1 arrays + `content_digest` bitwise.
- `g>0`: `T_new = P_deg·T0 + (I − P_deg)·Tk`, with `P_deg` from the fixed
  `REL_GAP_TOL=0.01` merge rule and `Tk` at each motif's calibrated v23 gain.
- No motif branch, no dual kernel, no curriculum, no lookup.
- `valid` equals Phase 1; ffl 549 / m4 1 `Tk`-undefined rows use the Phase 1 value
  (residual 0), recorded as `tk_native_valid`/`fallback_rows`.
- Target files use the Phase 1 provenance scalars and digest convention so the
  Phase 1 target classes load them.

## Verification
| candidate | tests | DDP gloo 4-rank | CUDA | guard | model diff |
|---|---|---|---|---|---|
| wedge | 51 passed | rc=0 | OK | 8 passed | zero |
| m4 | 53 passed | rc=0 | OK | 8 passed | zero |
| m3 | 56 passed | rc=0 | OK | 8 passed | zero |
| recip | 71 passed | rc=0 | OK | 8 passed | zero |
| ffl | 51 passed | rc=0 | OK | 8 passed | zero |

Gradcheck / zero-weight / same-degree / 5+ mutation coverage comes from the copied
Phase 1 suites included in those counts.

## Caveat
recip's gap rule gives 30 degenerate directions, not exactly 28; the two smallest
singular values form their own near-degenerate pair. With only 2 separated
directions, the kernel touches 7.7% of the spectral energy, so Phase 5 is nearly
identity for recip. This is recorded; no tolerance tuning was done.

## Boundaries
No Stage2, SID, Stage3 or Stage4 was run. `model/*.py` zero diff. No mechanism,
hyperparameter, protocol or evaluation-set change.
