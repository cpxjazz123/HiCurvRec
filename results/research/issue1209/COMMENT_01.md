## Issue #1209 completed

Implemented the framework-level Stage4 hard SID gate (`gate_version=issue1209.v1`) and pushed commit `6168f4da609e077e3d19f6102523a3211302be02`.

- **Hard rule**: official overall three-level SID collapse strictly `< 0.40` **AND** every actual RQ-VAE quantization layer `distinct(c_l) / K_l >= 0.50` (`ceil(K_l/2)`); fourth disambiguation column excluded.
- **Fail closed**: empty/missing/malformed SID, illegal codewords, missing checkpoint/embeddings, unknown layer/capacity, non-finite metrics, and old/SID/checkpoint-unbound receipts are rejected.
- **Receipts**: Stage3 export completion writes `results/stage2_RQ-VAE/<arm>/sid_quality_gate/<sid_sha256>.json`; Stage4 MCP revalidates or recomputes from raw artifacts; legacy receipts without per-layer metrics are not trusted.
- **All entry guards**: MCP `stage4_start` refuses before `Popen`; direct `train_HG-Rec.py` main, `run_stage3_*.py`, and `frozen_run.py` main/worker require a valid receipt. Test-only diagnostics force `NUM_EPOCHS=0`.
- **#1207 reproduction**: direct uniform fusion SID overall collapse `0.193610` but layer 1 usage `3/256` → refused with layer 1 details; `test_stage4_entry_refuses_1207_before_spawning_t5` proves no T5 process is spawned.
- **Tests**:
  - `tools/stage3_runtime/tests/test_issue1209_sid_gate.py`: 17 passed
  - combined gate/runtime tests: 37 passed in 12.38s
  - protected Stage4 trainer suite: 22 passed in 37.95s
  - Stage2 runtime receipt/determinism/launch tests: 28 passed in 69.47s
- **Historical offline audit** (`HISTORICAL_AUDIT.md/.json`): TIGER, Full graph, P4, K1,3, C4, direct uniform, learnable projection uniform, adaptive, hyperbolic supervision audited from existing artifacts only; no retraining/remapping and no historical result re-marked invalid.
- **Bypass assessment** in `REPORT.md`: no known formal Stage4 training entry remains unguarded.
- **No real Stage3/Stage4 training was launched** and no existing running training was terminated.

Artifacts: `results/research/issue1209/{REPORT.md,HARD_GATE_MATRIX.json,HARD_GATE_MATRIX.md,HISTORICAL_AUDIT.json,HISTORICAL_AUDIT.md,STATUS.json}`. Rules updated in `CLAUDE.md` §89.
