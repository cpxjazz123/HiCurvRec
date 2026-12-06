# Issue #719 report — frozen recip baseline calibration

## Scope

Three complete frozen-baseline runs were executed because #716 was 47 hits below
the old single-run gate and the issue explicitly authorized exactly three
baseline repetitions. The candidate was **not** retrained or modified.

Baseline verification: `graphcoord.py`, `graphrecip.py`,
`graphcoord_reference.py`, `train_rqvae.py`, `model/*.py` and the recip target
all match R2 206. `tests/test_graphrecip.py` differs from the R2 source tar archive
and is recorded; it does not affect training.

## Runs

| run | Stage2 run_id | SID SHA-256 | L3 collision | `l1_hard_er` | Stage3 hits | generation | Stage4 | R2 |
|---|---|---|---:|---:|---:|---|---|---|
| r1 | `issue719_baseline_r1` | `608d38cc…` | 0.0474703 | 18.3348 | **2,104** | `Dec-06-2026_12-13-46` | PASS | `376` |
| r2 | `issue719_baseline_r2` | `7d9e797d…` | 0.0466640 | 18.1968 | **2,227** | `Dec-06-2026_12-26-55` | PASS | `377` |
| r3b | `issue719_baseline_r3b` | `56ed9149…` | 0.0471679 | 19.1740 | **2,372** | `Dec-06-2026_12-41-09` | PASS | `378` |

A partial `issue719_baseline_r3` directory (no `src`, no workspace, no live
process, partial metrics only) is not a run and is excluded; `r3b` is the third
complete run.

Stage3 details: 150/150 epochs, 4 ranks, seed 42, beam 20, same-run trace.
Stage4 audits: `audit_20261206T012139Z`, `audit_20261206T013422Z`,
`audit_20261206T014912Z` — all PASS, `archive_ready=true`, `issues=[]`.

## Recalibrated baseline

| quantity | value |
|---|---:|
| runs | 2,104 / 2,227 / 2,372 |
| min / median / max | **2,104 / 2,227 / 2,372** |
| span | **268** (>150; uncertainty recorded) |
| raw #500 (disclosed only) | 2,132 |
| **baseline_ref(recip)** | **2,372** (three-run maximum) |
| **S(recip)** | **2,402** (maximum + 30) |

The span 268 exceeds the issue's 150-hit uncertainty flag. The new gate is
therefore provisional but still follows the required "maximum + 30" rule; no
baseline run was selected to favour a candidate.

## Re-evaluation

- **#716** (SignedGeodesicRecipRQ v2): **2,115 < 2,402**. Not passed.
- **#710** (SignedGeodesicRecipRQ v1): 2,105, record only.

The recip expert remains open. The next step is a new recip expert mechanism
Issue, not a retune of v2.
