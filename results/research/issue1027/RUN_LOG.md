# Issue #1027 run log

- Read #1027; INFRA_MODE FROZEN; scope = Phase 4 Tk gain + valid-mask repair.
- Read calibrated gains from the Phase 3 modules; all 0.116–0.468, none 0.01.
- Rebuilt `Tk` at the calibrated gain (`rebuild_tk.py`), with per-row T0 fallback
  and `tk_native_valid`/`fallback_rows`/`gain` recorded.
- Updated the Phase 4 module to require the gain and the native mask; target
  identity records `tk_gain`, `tk_gain_source`, `fallback_rows`,
  `tk_valid_native`.
- Rebuilt the g>0 Phase 4 targets; g=0 digests still equal Phase 1 (5/5).
- Re-ran diagnostics (`DIAGNOSIS.md`), full suites (49/51/54/69/49), DDP, CUDA and
  capacity guards.
- No Stage2/SID/Stage3/Stage4 command was run.
