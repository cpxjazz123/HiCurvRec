# Issue #1017 report

## Changes
- `graphcoord.py` (recip candidate): `truncated_svd_with_solver` with deterministic
  propack and a dense valid-submatrix fallback; fixed sign rule retained.
- `zero_diag.py` (recip): passes `valid` and records `svd_solver`.
- `geokernel_v23_recip.py`: identity records `svd_solver` from diagnostics.
- `l1_guard_capacity.py` + `tests/test_l1_guard_capacity.py`: added to wedge/m4/m3/ffl
  (recip already had them).
- `tests/test_sametarget.py` (recip): fail-closed replaced by deterministic active
  g>0 assertions (`propack`, rank 32, valid 2,052, digest equality).

## Results
| candidate | tests | DDP gloo 4-rank | CUDA | model diff | guard |
|---|---|---|---|---|---|
| wedge | 48 passed | rc=0 | OK | zero | present |
| m4 | 50 passed | rc=0 | OK | zero | present |
| m3 | 53 passed | rc=0 | OK | zero | present |
| recip | 54 passed | rc=0 | OK | zero | present |
| ffl | 48 passed | rc=0 | OK | zero | present |

recip g>0: `svd_solver=propack`, `rank=32`, `valid=2052`,
`kernel_min=0.9900498340719828`, `kernel_max=1.0100431106925447`,
`target_digest=e732bfaa41e7f8323e9c3f5f73de3dfbb7b7997071e34195d2bfd31db9d5506b`.
Two builds produced identical coordinates and digest. The target file
`recip_gpos_coords.npz` is evidence only; `g=0` remains the trainer default in
`results/research/issue1016/recip_sametarget_coords.npz`.

## Boundaries
No Stage2, SID export/admission, Stage3 or Stage4 was run. `model/*.py` is
byte-identical to each Phase 1 source. No mechanism constant or protocol changed.
