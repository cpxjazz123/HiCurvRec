# Issue #861 RUN_LOG — calibration input audit (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits.
- `audit_calibration.py`: for each motif loads the frozen calibration through its own tree loader,
  rebuilds the motif adjacency, recomputes the edge block distances with the shared curvdiff
  primitive, and measures block correlation, scale mismatch, per-block variance/effective rank and
  k-NN fidelity (k=10) for the calibration coords, per-block z-scored raw and raw.

## Results

See AUDIT.log and CALIBRATION_AUDIT.json.
