# Issue #748 report — K_geo v3 under the fixed Stage3 protocol

## Verdict
**Archived PASS, mechanism still below the target.** Correcting the Stage3 protocol raised v3 from the invalid 2,332 run to **2,466 / 24,772** (R@10 **0.0995478766**): **+134 hits** over the 4×-underfit run, **+15** over the frozen baseline (2,451), but **−12 vs K_geo v1 (2,478)** and **−144 vs #579 (2,610)**. The v3 kernel is not suitable for four-motif migration.

## Protocol repaired
- Stage3 rerun through `stage3_start` with the restored canonical trainer: 4-rank DDP, **per-rank batch 1024**, **global 4096**, 150 epochs, seed 42, beam 20.
- Same-run trace: `decode_trace_shards/`, `decode_trace.npz`, `decode_trace_manifest.json`, `decode_trace_table.csv`; trace `rank_mismatches=0`.
- `test_final.json` carries `archive_binding`, `archive_binding_sha256`, `stage3_checkpoint_sha256`.
- Stage4: **PASS**, `archive_ready=true`, `issues=[]` (`audit_20261206T080925Z.json`).
- R2: **`r2:genrec/389/`** (51 files).

## Result
| item | value |
|---|---:|
| Stage3 generation | `Dec-06-2026_19-01-05` |
| hits | **2,466 / 24,772** |
| R@10 | **0.0995478766** |
| R@5 | 0.0796867431 |
| first loss L1 / L2 / L3 / full | 11,989 / 8,120 / 1,370 / 827 |
| conditional L2\|L1 | 0.364781 |
| conditional L3\|L2 | 0.706198 |
| zero-hit L1 / L2 / L3 / full | 0.483974 / 0.811763 / 0.867068 / 0.900452 |

## Paired comparison (same 24,772 rows)
| reference | hits | delta | gained / lost rows |
|---|---:|---:|---:|
| baseline #501 | 2,451 | **+15** | 488 / 473 |
| #739 unified | 2,459 | +7 | 434 / 427 |
| K_geo v1 #741 | 2,478 | **−12** | 437 / 449 |
| R2 163 | 2,550 | −84 | 419 / 503 |
| #647 overlapdamp v2 | 2,578 | −112 | 396 / 508 |
| #579 double kernel | 2,610 | **−144** | 361 / 505 |
| #604 double kernel | 2,611 | −145 | 361 / 506 |

The large gained/lost churn (≈440 each versus v1) shows that the v3 rank ordering is not a strict improvement; it trades many rows.

## Fix verification
The Stage3 source regression was repaired in `77489f3af`: production trainer restored, batch 1024, in-test trace, checkpoint SHA, and a barrier before every rank loads the test checkpoint. Contract tests: **32 passed**. The archived trace replay has **0 rank mismatches**, confirming the earlier 1,044 mismatches were the removed checkpoint-handoff race, not the beam decoder.

## Decision / v4 direction
Do **not** migrate v3. Its edge ranking matches #579 (Spearman 0.99983), but its amplitude dynamic range over-damps retrieval-relevant edges. The next iteration should decouple **rank** from **amplitude**: keep a curvature-only monotone score, then calibrate its marginal with a fixed monotone map to a target dynamic range (or a monotone spline fitted on the frozen calibration), with the zero-curvature branch returning exactly 1. Do not add a second multiplicative kernel or the `+1` residual head.
