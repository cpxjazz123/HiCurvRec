# Diagnosis and target statistics

Phase 3 (same-target, full kernel) was motif-dependent: m3 POSITIVE, ffl PARTIAL,
wedge/m4/recip NEGATIVE. Working hypothesis: full-kernel application damages the
dominant retrieval subspace, so Phase 4 keeps the top-8 Phase 1 subspace and
applies the v23 kernel only to the residual.

## Reconstruction of `Tk`
`Tk` is built once per motif with the Phase 3 module at `gain=0.01` and consumed
read-only: wedge/m4/m3/ffl built here; recip reuses the deterministic propack
target from #1017 (`recip_gpos_coords.npz`).

## Target statistics (k=8)

| motif | top-8 energy fraction | Procrustes vs Phase 1 | Procrustes vs v23 | valid |
|---|---:|---:|---:|---:|
| wedge | 0.526 | 0.2549 | 0.0407 | 9,913 |
| m4 | 0.667 | 0.0419 | 0.0069 | 9,755 |
| m3 | 0.377 | 0.0478 | 0.0004 | 7,852 |
| recip | 0.280 | 0.2506 | 0.0008 | 2,052 |
| ffl | 0.381 | 1.3832 | 0.1984 | 7,432 |

`g=0` digests equal the Phase 1 frozen digests for all five
(`4f60717c…`, `b361d940…`, `48869ef8…`, `49c1d01c…`, `930bd747…`).

## Valid-mask note
`Tk` has 5,883 valid rows for ffl (549 fewer than Phase 1) and 9,754 for m4
(1 fewer). To satisfy "valid 与 Phase 1 一致", the candidate keeps the Phase 1
valid mask and records `valid_mask_forced`, `tk_valid`, `tk_valid_dropped`,
`tk_valid_added` in the identity; it does not silently adopt the smaller mask.
