# Issue #1209 report — framework-level Stage4 hard SID gate

## Implemented

- `tools/stage3_runtime/sid_quality.py` (`gate_version=issue1209.v1`, `schema=genrec.stage4.sid_gate/1`):
  - preserves the official three-level collapse definition and enforces strictly `< 0.40`;
  - checks every actual RQ-VAE layer `distinct(c_l) / K_l >= 0.50` (`ceil(K_l/2)`), with capacities read from the checkpoint's configured codebook tables (including standard RQ, OPQ, GAQO, post-hoc PRQ, HyperVQ);
  - validates SID keys/row widths/integer tokens/range; fourth disambiguation column excluded from utilization;
  - fails closed on empty/missing/malformed SID, missing checkpoint/embeddings, unknown capacity/layer count, non-finite diagnostics;
  - reports per-layer used/capacity/utilization/passed, overall collapse, gate version, SID/checkpoint SHA256, dataset, arm, failure reasons and repair advice;
  - quant_error/effective_rank remain diagnostics (warnings only), per previous policy;
  - CLI `--write-receipt` writes `results/stage2_RQ-VAE/<arm>/sid_quality_gate/<sid_sha256>.json`.
- `tools/stage3_runtime/service.py`:
  - `stage4_start` verifies/reuses only current-gate receipts bound to current SID + checkpoint bytes; old receipts (missing per-layer metrics) or hash mismatches re-run raw-artifact evaluation and rewrite the receipt;
  - gate failure returns detailed verdict and refuses before any T5 process is spawned;
  - waiver flag cannot bypass issue1209 (`allow=False`, failure reason recorded);
  - receipt records immutable run/export bindings when available.
- `tools/stage2_runtime/service.py`:
  - Stage3 SID export completion writes the gate receipt via `_write_sid_gate_receipt_for_sid` and records receipt path/exit code in `completion_receipt.json`.
- Direct/frozen launch guards:
  - `stage3_T5Train/train_HG-Rec.py::main` calls `_enforce_stage4_sid_gate()` for training (`NUM_EPOCHS > 0`) and verifies the receipt;
  - `tools/stage3_runtime/frozen_run.py::main` and `--worker` require verified receipt;
  - legacy `stage3_T5Train/scripts/run_stage3_*.py` enter guarded `trainer.main()`.
- `CLAUDE.md` §89 and MCP tool description updated.

## Verification executed

- `tools/stage3_runtime/tests/test_issue1209_sid_gate.py`: **17 passed** (table cases incl. #1207, odd capacity/2 layers, disambiguation, cumulative prefix, fail-closed artifacts, receipt binding/old receipt, CLI receipt, MCP block/allow, Stage2 receipt helper, frozen guard).
- Combined gate/runtime tests: `test_issue1209_sid_gate.py`, `test_stage3_collision_gate.py`, `test_sid_quality_gaoq.py`, `test_sid_quality_post_hoc.py`, `test_stage3_layer_record.py`, `test_stage3_requires_immutable_generation.py`, `test_frozen_run.py`: **37 passed in 12.38s**.
- Protected Stage4 trainer tests (`genrec_env` python3.10): `stage3_T5Train/tests results/research/issue420/tests results/research/issue139/test_decode_trace_shards.py`: **22 passed in 37.95s**.
- Stage2 runtime receipt/determinism/launch tests: **28 passed in 69.47s**.
- No real Stage3/Stage4 training launched, no historical experiment rerun/remapped/invalidated.

## Historical offline audit

Existing artifacts audited in `HISTORICAL_AUDIT.md` / `.json` (missing = N/A, no retraining):

| Arm | Old collapse | L1 | L2 | L3 | New gate |
|---|---:|---|---|---|---|
| TIGER | 0.104515 | 117/256 (0.4570) | 205/256 (0.8008) | 256/256 (1.0000) | FAIL |
| Full graph | 0.054928 | 45/256 (0.1758) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |
| P4 | 0.073070 | 24/256 (0.0938) | 253/256 (0.9883) | 256/256 (1.0000) | FAIL |
| K1,3 | 0.042129 | 28/256 (0.1094) | 255/256 (0.9961) | 256/256 (1.0000) | FAIL |
| C4 | 0.044144 | 34/256 (0.1328) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |
| Direct uniform fusion (#1207) | 0.193610 | 3/256 (0.0117) | 249/256 (0.9727) | 256/256 (1.0000) | FAIL |
| Learnable projection uniform fusion | 0.048176 | 52/256 (0.2031) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |
| Adaptive fusion | 0.022274 | 150/256 (0.5859) | 256/256 (1.0000) | 256/256 (1.0000) | PASS |
| Hyperbolic structure supervision | 0.037795 | 127/256 (0.4961) | 256/256 (1.0000) | 256/256 (1.0000) | FAIL |

#1207 direct uniform fusion is blocked specifically by L1 `3/256 < 128/256` even though overall collapse 0.193610 < 0.40.

## Stage4 bypass assessment

Formal launch paths checked:
- MCP `tools/stage4/server.py::stage4_start` → `tool_stage3_start`: guarded before `Popen`; tested blocked (#1207) and allowed (both criteria pass).
- Direct `python stage3_T5Train/train_HG-Rec.py`: `main()` guard verifies receipt before config/model/training; missing/old/mismatched receipt raises.
- `stage3_T5Train/scripts/run_stage3_*.py`: invoke the guarded trainer `main()`.
- `tools/stage3_runtime/frozen_run.py`: both main and worker paths require receipt.
- Research diagnostics (`tools/research/rq2_stage3_predictions.py`, `tools/research/stage4_prediction_dump.py`) force `NUM_EPOCHS=0` + `TEST_ONLY_CKPT`, i.e. test-only evaluation, not Stage4 training; they are not training bypasses.

No known formal Stage4 training entry remains unguarded. Guard relies on local receipt file + SID/checkpoint SHA256 binding; a malicious local user who can arbitrarily write files is outside the repository execution threat model.
