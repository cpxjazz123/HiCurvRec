# Issue #1027 verdict

PASS for the repair scope.

- `Tk` uses each motif's calibrated v23 gain (wedge 0.405094, m4 0.116375,
  m3 0.160922, recip 0.468278, ffl 0.198030); `0.01` is removed and a missing
  gain fails closed. Gain and its source are in every target identity.
- Every Phase 1-valid row has a defined Tk value: ffl 549 and m4 1 fallback rows
  copy `T0` (residual 0); `tk_native_valid`/`fallback_rows` are recorded and the
  finiteness of those rows is asserted in tests.
- `g=0` is bitwise equal to Phase 1 for all five digests.
- Tests 49/51/54/69/49 pass; DDP gloo 4-rank, CUDA and capacity guards pass;
  `model/*.py` zero diff.
- Recorded consequence: at the true calibrated gain the perturbation is much
  larger (Procrustes 0.2582–1.3791), so the "dominant subspace preserved" premise
  is weaker than the fixed-gain run implied.
- No training; no Stage2/SID/Stage3/Stage4.
