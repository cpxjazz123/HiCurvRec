# Issue #1154 verdict

**PASS (implementation-only; no training).**

| requirement | actual | evidence | verdict |
|---|---|---|---|
| export uses frozen Phase-1 L1 | adapter `W.forward_v60`; probe `same_l1=1.0` | `v60_export.py`, `export_probe/probe.json` | PASS |
| fail-fast on L1 mismatch | generic path 1,057 mismatches raises; real v60e table raises | `tests/test_v60f.py`, `DIAGNOSIS.md` | PASS |
| manifest `.sha256` + `stage2_changed=0` | `write_manifest`/`validate_manifest`; 13 identity tests | `v60_export.py`, `pytest_stage2_identity.log` | PASS |
| single-card 1024x4 | `1024*1*4=4096`; step-due tests | `train_rqvae.py`, `tests/test_v60f.py` | PASS |
| half split | pure-query analyzer + tests; v60e underpowered (no predictions) | `half_split.py`, `HALF_SPLIT.json` | PASS / ATTRIBUTION_UNDERPOWERED |
| preserve frozen components | Delta `f1ea4cc2...`; model 4/4; gates; 26 tests | `MODULE_CHECKS.json` | PASS |
| preserve frozen components | Delta `f1ea4cc2...`; model 4/4; gates; 25 tests | `MODULE_CHECKS.json` | PASS |
| no training | no Stage2/SID/Stage3/Stage4/R2 started | `CHECK_1.md` | PASS |

## Explanation and boundary

The fix is at the export boundary, not the mechanism math. The adapter reproduces
the trainer's table exactly on the real v60e checkpoint, and the old generic path
is demonstrably rejected. No claim is made that v60e's retrieval result is
positive: it remains `full=1,982`; this issue only repairs the invalid export
that contaminated that result.

The v60e half-split attribution cannot be computed from COUNT_ONLY aggregate
hits; it is explicitly `ATTRIBUTION_UNDERPOWERED`, not filled with invented
numbers. A future run must supply aligned per-user outputs before this statistic
can become `OK`.

## Close checks

1. Production code implemented: **YES**.
2. Required tests executed: **YES** (25 candidate / 13 identity / probe / precheck).
3. Required training executed: **N/A by explicit issue boundary** (no training).
4. Infra boundary: **BUILD** authorized by the export-path sentence; only the
   export boundary and its stale test import changed; recorded in `INFRA.md`.
5. Remaining executable task: **NO** within the no-training issue scope.
