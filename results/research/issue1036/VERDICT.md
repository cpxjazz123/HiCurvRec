# Issue #1036 verdict

PASS.

- U1b applies the rank-1 potential to the normalised operator (`S' = D_p S D_p`),
  fixing the #1035 placement; the corrected attribution (binaryisation, not
  normalisation cancellation) is recorded.
- All five targets are active: Procrustes vs Phase 1 0.0533-1.0336, `S` delta nnz
  136,034-230,728, digests differ.
- `c=0` and `gamma=0` are bitwise equal to the Phase 1 builder.
- Tests 50/45/45/47/44 pass; DDP, CUDA and identity checks pass; `model/*.py`
  zero diff; no training.
