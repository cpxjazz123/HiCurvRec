# Issue #551 verdict — the zero-hand-change migration to graphm3 is negative

## Answers
- **Mechanism transfer?** No. The identical #550 CurvDiff mechanism (9-line diff: motif source +
  target identity) returns **2,289 hits**, `−179` vs the graphm3 baseline (2,468), `−162` vs the
  wedge baseline (2,451), `−164` vs #550 (2,453), `+30` vs the buggy #545 (2,259), `+196` vs
  base_rq, `−261 / −277` vs R2 163/123.
- **Root cause?** graphm3's Euclidean distortion is small (`audit_loss 0.0452` vs wedge `0.2122`);
  the fixed manifold still beats c=0 in the raw frame (adaptive `0.006968` < c=0 `0.008304` <
  SVD32 `0.177669`), but the final isotropic Euclidean frame is much worse than c=0
  (`0.078508` vs `0.009818`). The SID collision rises to `0.0849` (graphm3 baseline `0.0713`),
  and Stage3 loses L1 (−118), L2 (−126) and 4th-code (−136) failures, while L3 improves (+201).
- **Cross-motif curvature:** graphm3 `c* = [+0.5917,+0.5433,+0.5109,+0.3813]` (all positive) vs
  wedge `[-0.3187,+0.6222,+0.6609,+0.6451]` (mixed); the closed triangle motif drives positive
  curvature, the open wedge mixture.
- **Knowledge:** the mechanism is not universally positive. On a low-Euclidean-distortion motif
  the isotropic transfer erases the raw manifold gain and the SID/Stage3 result falls below the
  Euclidean baseline. This is the first phase-two failure, recorded, not hidden.

## Acceptance checklist
| id | requirement | evidence | verdict |
|---|---|---|---|
| C1 | provenance, zero-hand-change diff, frozen inputs | `PROVENANCE.json`: baseline `1165c4ed…`, 9 mechanism diff lines vs #550 | PASS |
| C2 | 7 core files byte-identical; `curvdiff.py` + sidecar; trainer binds target | `PROVENANCE.json`; target sha `e8d152d8…` | PASS |
| C3 | gradcheck/tests | 57 tests, gradcheck all branches, tree/sphere sign probes | PASS |
| C4 | real graphm3 build, three-way audits, coverage `0.7913727071`, c* vs wedge | `curvdiff_stats.json`; target sha `e8d152d8…` | PASS |
| C5 | mutations, four-rank smoke | 6 mutations; `DDP_OK world=4` | PASS |
| C6 | Stage2 four ranks, 1000 epochs | `stage2_526e2029188f4985b056db998bdcb48e`; collision `0.084660`, occupancy `229/256/256`; audit loss `0.048826`; `l1_hard_er 11.6347` | PASS |
| C7 | SID gate | collision `0.0849 < 0.40`, quant `0.0581`, rank `4.49`; allow | PASS |
| C8 | Stage3 four ranks, 150 epochs, beam 20, same-run trace | `Dec-03-2026_17-27-11`; test sha `23701fff…`; trace sha `db2598bf…` | PASS |
| C9 | Stage4 PASS + R2 | `audit_20261203T063622Z.json` PASS, `archive_ready=true`; R2 `r2:genrec/244/` (52 files, ledger 259) | PASS |
| C10 | report vs graphm3/#545/#550/base/R2 | `stage3_analysis.json` | PASS |
| C11 | next migrations (graphm4 2,306, graphffl 2,304) | migration 1/3 is this issue; 2/3 and 3/3 are the next phase | phase-two continuation |

## Target audits (26,212 held-out pairs)
| candidate | frame | log distortion | rel. mean | rel. median | Spearman |
|---|---|---:|---:|---:|---:|
| SVD32 | raw | 0.177669 | 1.224431 | 0.720086 | 0.498098 |
| c=0 | raw | 0.008304 | 0.100545 | 0.064407 | 0.971700 |
| adaptive | raw | **0.006968** | **0.090287** | **0.062740** | 0.969347 |
| SVD32 | isotropic | 0.177668 | 1.225608 | 0.719839 | 0.498780 |
| c=0 | isotropic | **0.009818** | **0.114371** | **0.079887** | 0.963618 |
| adaptive | isotropic | 0.078508 | 1.214924 | 0.127112 | 0.892078 |

`c* = [+0.5917,+0.5433,+0.5109,+0.3813]`; dynamic scales `[0.9713,0.9822,0.9829,0.9790]`;
isotropic `sd=0.974262`.

## Stage3 decomposition (24,772 rows)
| metric | candidate | graphm3 |
|---|---:|---:|
| hits | **2,289** | 2,468 |
| L1 first failures | 12,389 | 12,271 |
| L2 first failures | 8,230 | 8,104 |
| L3 first failures | **960** | 1,161 |
| 4th first failures | 904 | 768 |
| L2\|L1 | 0.33538 | 0.35173 |
| L3\|L2 | **0.76884** | 0.73596 |
| full\|L3 | 0.28312 | 0.23733 |
| zero-hit L1/L2/L3 | 0.50012 / 0.83235 / 0.87110 | — |
| `er = p_pos / p_neg` | 11.63474 | — |

## Hypotheses
- H10 (graphm3 migration beats 2,468): **REFUTED**.
- H11 (graphm3 curvature differs from wedge): **SUPPORTED** — all-positive vs mixed.
- H12 (low Euclidean distortion leaves little headroom): **SUPPORTED** — the raw gain does not
  survive the isotropic transfer; Stage3 is 179 below the baseline.

## Closing checklist
1. Production code implemented: yes.
2. Tests executed: yes (57 + 6 mutations + four-rank smoke + admission).
3. Training completed: yes (`stage2_526e2029…`, `Dec-03-2026_17-27-11`).
4. Infra boundary: FROZEN respected; sidecar identity reused.
5. Remaining work: migration 2/3 (graphm4) and 3/3 (graphffl) are the next phase issues.

## Status
Issue **CLOSED / COMPLETED** with a negative migration result. Stage4 PASS
`audit_20261203T063622Z.json`; R2 `r2:genrec/244/`.
