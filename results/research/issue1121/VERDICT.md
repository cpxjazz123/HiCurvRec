# VERDICT - Issue #1121

**PASS_FIRST_STAGE_NONZERO_MODE_HEATKERNEL**

- v49's failure mode is removed: 235 zero modes are separated, zero weights are
  exactly 1, and the active top-64 is 64 nonzero modes with curvature-dependent
  weights (`0.2418..0.9927`).
- Target SHA `7a469de9...`; digest `2bb1a119...`; rank 32; valid 2,052.
- Full tree tests: **69 passed**.
- No Stage2/SID/Stage3/Stage4/R2/training, per issue #1121.
- Next authorized phase is a separate training issue; this issue does not claim
  Stage3 recall.
