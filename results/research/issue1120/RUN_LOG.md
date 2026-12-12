# Issue #1120 run log

- 2026-12-12: read issue #1120; copied the frozen recip base tree.
- Added `heatkernel.py`: fixed reciprocal `A`, `S`, `L=I-S`, exact Ollivier
  curvature mean, `t=exp(-kappa_mean)`, dense subset eigensolve of `L`,
  top-64 heat components, rank 32, Phase 1 standardization.
- First sparse ARPACK `eigsh(which="SA")` attempt was stopped after 9 minutes
  (CPU-heavy, no result); switched to a deterministic dense subset eigensolve.
- Built target in 18.8 s; target SHA/digest recorded in `target_identity.json`.
- Added `tests/test_heatkernel.py`; full tree tests: `68 passed`.
- `degeneracy_check.py`: 2,052 valid nodes, 235 weak components; top-64
  eigenvalues all ~0; weights all ~1; `t` effect `8.88e-16`.
- Whitebox verdict: **REJECTED_DEGENERATE_TOP64**.
