# Issue #1209 hard Stage4 SID gate matrix

Gate version: `issue1209.v1` (`genrec.stage4.sid_gate/1`).

Mandatory logical AND:

1. Official overall three-level SID collapse `1 - distinct(three-code tuples) / items < 0.40` (strict; no disambiguation column).
2. Every actual RQ-VAE quantization layer `l`: `distinct(c_l) / K_l >= 0.50`, i.e. at least `ceil(K_l/2)` distinct codes. Fourth disambiguation column is excluded.

| Case | Overall collapse | Layer used / capacity (256 each) | Expected |
|---|---:|---|---|
| All pass | 0.39 | 128 / 128 / 128 | PASS |
| Overall boundary | 0.40 | 128 / 128 / 128 | FAIL |
| Layer 1 low | 0.19 | 127 / 256 / 256 | FAIL |
| Layer 2 low | 0.19 | 256 / 127 / 256 | FAIL |
| Layer 3 low | 0.19 | 256 / 256 / 127 | FAIL |
| Reproduce #1207 direct uniform | 0.193610 | 3 / 249 / 256 | FAIL |

Additional coverage in `tools/stage3_runtime/tests/test_issue1209_sid_gate.py`:
- 2-layer / odd capacity boundary (`ceil(5/2)=3`);
- fourth disambiguation column does not change utilization;
- per-layer counts are not cumulative-prefix counts;
- missing/empty/malformed/illegal SID, missing checkpoint/embeddings, missing codebooks, non-finite diagnostics fail closed;
- old/stale/SID-hash-mismatched/checkpoint-hash-mismatched receipts revalidate raw artifacts;
- Stage4 MCP refuses #1207 before `Popen`; passing gate allows launch;
- Stage2 completion helper generates the post-export receipt;
- frozen launcher requires verified receipt.

Historical audit of existing artifacts is in `HISTORICAL_AUDIT.md` / `HISTORICAL_AUDIT.json`.
