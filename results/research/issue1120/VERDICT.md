# VERDICT - Issue #1120

**REJECTED_DEGENERATE_TOP64**

The top-64 heat-kernel subspace on the frozen reciprocal graph is entirely the
zero-eigenvalue subspace of 235 disconnected component indicators. Curvature
sets `t`, but `t` does not change the selected subspace or target at machine
precision. The mechanism as pre-registered cannot be evaluated as a curvature
mechanism.

- No Stage2/SID/Stage3/Stage4.
- Tree tests: `68 passed`.
- Evidence: `DEGENERACY.md`, `DEGENERACY.json`, `REPORT.md`,
  `target/target_identity.json`, `pytest_all.log`.
- Next step requires a new issue with a connected-graph or nonzero-mode
  operator definition; this issue does not silently redefine it.
