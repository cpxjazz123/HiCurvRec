# Issue #550 verdict — the three #545 defects are real; the wedge arm clears its bar by 2 hits

## Answers
- **Root cause resolved?** The three implementation defects are fixed and machine-checked:
  full-autograd `sqrt(|c|)` (gradcheck all branches), the complete `exp→Möbius→log` path for general
  two-point pairs, dynamic block RMS scales, and a global isotropic endpoint sd. Adaptive now beats
  the c=0 control in the raw manifold frame (log `0.004835` vs `0.008128`) and beats SVD32 in both
  frames. In the final isotropic Euclidean frame the c=0 control is still better
  (`0.008280` vs adaptive `0.042330`); this is the remaining geometric caveat, recorded, not hidden.
- **Mechanism effective?** Marginally positive on its target: Stage3 **2,453 hits**, `+2` over the
  graphwedge Euclidean baseline (2,451) and thus over the issue's `> 2,451` bar. It is `−15` vs
  graphm3, `+194` vs #545, `+141` vs #542, `−97` vs R2 163, `−113` vs R2 123, `+360` vs base_rq.
- **Recommended metric improved?** Yes vs the named graphwedge baseline, by 2 hits; the L3|L2
  conditional jumps to **0.864402** (graphwedge `0.778250`), while L1 loses 372 first failures
  (13,179 vs 12,807) and the 4th code loses 117 (779 vs 662), netting +2.
- **Knowledge:** the detached-gradient and anisotropic-standardization defects were real; fixing
  them reverses the #545 sign of the raw adaptive-vs-c0 comparison. The remaining limit is the
  Euclidean coordinate transfer: the isotropic frame does not carry the geodesic curvature advantage,
  so the net recall gain is only 2 hits despite the much better raw manifold fit.

## Acceptance checklist
| id | requirement | evidence | verdict |
|---|---|---|---|
| C1 | provenance, frozen inputs | `PROVENANCE.json`, baseline commit, four input SHAs | PASS |
| C2 | six files byte-identical; `curvdiff.py` + sidecar; trainer loads target | provenance shows only `train_rqvae.py` changed; target sha `28750276…` | PASS |
| C3 | gradcheck, continuity, zero, isotropy, identities, sign probes, same-degree, zero-weight | gradcheck all branches; 52 tests; tree `0.007123<0.018790`, c=`[-0.533,+0.224,0,0]`; sphere `0.000218<0.004359`, c=`[+0.110,+0.176,0,0]`; isotropic equality 1e-9 | PASS |
| C4 | real wedge build, three-way audit raw+isotropic, coverage, SHA | target `28750276…`, coverage `0.9990929248135456`; audits below | PASS |
| C5 | mutations, four-rank smoke | 6 mutations; `DDP_OK world=4 loss=1.63077152` | PASS |
| C6 | Stage2 four ranks, 1000 epochs | `stage2_146647a086b947718b29304efbc852d1`; collision `0.033763`, occupancy `252/256/256`; audit loss `0.223158`; `l1_hard_er 14.01552` | PASS |
| C7 | SID gate | collision `0.033864 < 0.40`; quant `0.1092`, rank `9.63` warnings only; allow | PASS |
| C8 | Stage3 four ranks, 150 epochs, beam 20, same-run trace | `Dec-03-2026_16-49-25`; test final sha `7d976ae3…`; trace sha `a6c9be99…`; rank mismatches 0 | PASS |
| C9 | Stage4 PASS + R2 | `audit_20261203T055902Z.json` PASS, `archive_ready=true`; R2 `r2:genrec/242/` (51 files, ledger 257) | PASS |
| C10 | paired report and decomposition | `stage3_analysis.json` | PASS |
| C11 | phase-two trigger if hits > 2,451 | 2,453 > 2,451: phase one achieved; the identical-mechanism migration to graphm3/m4/ffl is the next three-arm phase (not part of this phase-one run) | PASS (trigger) |

## Target audits (26,213 held-out pairs)
| candidate | frame | log distortion | rel. mean | rel. median | Spearman | local / global |
|---|---|---:|---:|---:|---:|---|
| SVD32 | raw | 0.047605 | 0.339857 | 0.232983 | 0.465064 | 0.684287 / 0.167167 |
| c=0 | raw | 0.008128 | 0.096691 | 0.071773 | 0.919170 | 0.956175 / 0.854380 |
| adaptive | raw | **0.004835** | **0.070166** | **0.051633** | **0.955869** | **0.975055 / 0.923464** |
| SVD32 | isotropic | 0.048697 | 0.348387 | 0.239209 | 0.431644 | 0.658559 / 0.127191 |
| c=0 | isotropic | **0.008280** | **0.097952** | **0.073987** | **0.920231** | 0.956911 / 0.856069 |
| adaptive | isotropic | 0.042330 | 0.332881 | 0.228813 | 0.444453 | 0.670793 / 0.136863 |

`c* = [-0.3187, +0.6222, +0.6609, +0.6451]`; `max|c*| = 0.6609`; dynamic scales
`[0.8213,0.9957,0.9963,0.9961]`; isotropic `sd=0.954871`.

## Stage3 decomposition (24,772 rows)
| metric | candidate | graphwedge |
|---|---:|---:|
| hits | **2,453** | 2,451 |
| L1 first failures | 13,179 | 12,807 |
| L2 first failures | 7,854 | 7,965 |
| L3 first failures | **507** | 887 |
| 4th first failures | 779 | 662 |
| L2\|L1 | 0.32252 | 0.33431 |
| L3\|L2 | **0.86440** | 0.77825 |
| full\|L3 | 0.24103 | 0.21266 |
| zero-hit L1/L2/L3 | 0.53201 / 0.84906 / 0.86953 | — |
| `er = p_pos / p_neg` | 14.01552 | — |

## Hypotheses
- H7 (the three #545 defects caused the curvature misfit; the fix beats c=0 and 2,451): **SUPPORTED**
  in the raw frame and on Stage3, with the isotropic-frame c=0 caveat above.
- H8 (wedge's higher Euclidean distortion gives curvature headroom): **SUPPORTED** — raw adaptive
  beats c=0 (`0.0048` vs `0.0081`), unlike #545.
- H9 (curvature still does not transfer): **REFUTED** on the issue's bar — 2,453 > 2,451, though the
  net gain is only 2 hits and the L1/4th losses offset the L3 gain.

## Closing checklist
1. Production code implemented: yes.
2. Tests executed: yes (52 tests + 6 mutations + four-rank smoke + admission).
3. Training completed: yes (`stage2_146647…`, `Dec-03-2026_16-49-25`).
4. Infra boundary: FROZEN respected; the sidecar mechanism merged in `e98b4f40fb` was reused.
5. Remaining executable work: none in this phase-one issue; the C11 migration is the next phase.

## Status
Issue **CLOSED / COMPLETED**. Stage4 PASS `audit_20261203T055902Z.json`; R2 `r2:genrec/242/`.
