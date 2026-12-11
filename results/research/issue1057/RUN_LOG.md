# Issue #1057 run log

- Read issue and rejected any formal Stage2/SID/Stage3/Stage4 work (issue is `禁训`).
- Copied five Euclidean Phase 1 bases into five direct `stage2_RQ-VAE/<ARM>/` active trees.
- Added gated v23 kernel, gate, gated-target, probe harness, `zero_diag`, and trainer wiring.
- Set `RESEARCH_ALWAYS_ON = True`; deployment gate remains available but is not an iteration gate.
- Fixed `load_probe_passed` to reject `fixture: true`.
- Built all five ON targets with `research_always_on=True`; all recorded `gain > 0`,
  `kernel_active=true`, `kernel_weight_all_one=false`, and target digest != frozen digest.
- Ran fixture tests: 10 active-tree fixture tests + 2 curvature tests passed.
- Ran wiring tests: 5 passed.
- Ran full active-tree suites: m3 47, m4 44, ffl 42, wedge 42, recip 67 passed.
- Verified `stage2_trees()` sees all five active trees and `model/*.py` is 20/20 byte-identical.
- No training was launched.
