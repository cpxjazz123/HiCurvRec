# Issue #545 verdict — curvature is not the lever; the stress embedding damages L1

## Answers to the four required questions
- **Root cause resolved?** No. The 32-d target distortion is real: the frozen SVD32 target has
  held-out raw log distortion `0.177669` / relative error `1.231523`. The c=0 stress refinement
  lowers it to `0.004711` / `0.071948`; the adaptive-curvature embedding reaches
  `0.006206` / `0.083616`. The c=0 control beats the adaptive target on **every** mean and
  median metric in both the raw and the standardized frame. Curvature is therefore not the
  source of the geometric gain.
- **Mechanism effective?** No. Stage3 `test_R@10 = 0.09119166801227192` (2,259 hits) on the same
  24,772 rows: **−209 vs graphm3** (2,468), −53 vs #542 (2,312), −121 vs gyrocurv2 (2,380),
  −45 vs graphffl (2,304), −47 vs graphm4 (2,306), −192 vs graphwedge (2,451), −291 vs R2 163
  (2,550), −307 vs R2 123 (2,566), +166 vs base_rq (2,093).
- **Recommended metric improved?** No.
- **Knowledge increment?** Two measured facts: (i) reducing the target's full-spectrum distance
  distortion does not by itself improve Stage3 — the c=0 target is far more faithful than
  graphm3 and still lost; (ii) the damage is concentrated in L1 (`12,979` first failures vs
  `12,271` for graphm3, +708), while L2/L3 improve (`7,888` vs `8,104`; `862` vs `1,161`). The
  weak anchor (`1e-3`) lets the stress fit rotate the principal-spectrum coordinates that L1
  depends on. Standardizing after the manifold fit erases most of the curvature geometry:
  adaptive raw `0.006206` → standardized `0.061311`; c=0 raw `0.004711` → standardized `0.005446`.

## Acceptance checklist
| id | requirement | evidence | verdict |
|---|---|---|---|
| C1 | provenance, frozen inputs | `PROVENANCE.json`; baseline `1165c4ed228d`; four frozen SHAs | PASS |
| C2 | six files byte-identical; `curvdiff.py`; trainer binds the target | `PROVENANCE.json` (only `train_rqvae.py` changed); target SHA `d9d4183b…` | PASS |
| C3 | offline geometry gate, c* nonzero, tests | `curvdiff_stats.json`; `max|c*| = 0.34134 > 0.02`; gate vs SVD32 PASS in both frames; 51 tests passed | PASS (with the c=0 diagnostic disclosed) |
| C4 | real-G deterministic build, held-out comparisons, coverage | `motif_tri_curvdiff_coords.npz` SHA `d9d4183b…b3337`; coverage `0.7913727071155009`; audits below | PASS |
| C5 | mutations and four-rank smoke | 6 mutations caught; `DDP_OK world=4 loss=1.63077152 coord=0.00829349` | PASS |
| C6 | Stage2 four ranks, 1000 epochs, export metrics | run `stage2_289b7bbad1dd46cdb70844d82d65f6bc`; collision `0.069341`; occupancy `240/256/256`; audit loss `0.053142`; swap `6.36e-05`; head `75493d3c…`; checkpoint `904e7478…` (Stage3 record) | PASS |
| C7 | SID admission gate | collision `0.0694 < 0.40`; quant `0.0624`; effective rank `5.70`; allow | PASS |
| C8 | Stage3 four ranks, 150 epochs, beam 20, same-run trace | generation `Dec-03-2026_16-02-25`; `test_final.json` SHA `53383edc…`; `decode_trace.npz` SHA `f8a3544e…`; `rank_mismatches=0` per audit | PASS |
| C9 | Stage4 PASS + R2 archive | audit `audit_20261203T051726Z.json`: PASS, `archive_ready=true`, `issues=[]`; R2 `r2:genrec/241/` (51 files, ledger 256) | PASS |
| C10 | report paired differences and decomposition | `stage3_analysis.json` | PASS |
| C11 | migrate only if hits > 2,468 | 2,259 ≤ 2,468 | NOT_APPLICABLE |

## Held-out geometry (26,212 pairs)
| candidate | frame | log distortion | rel. mean | rel. median | Spearman | local / global |
|---|---|---:|---:|---:|---:|---|
| SVD32 `c≡0` | raw | 0.177669 | 1.231523 | 0.720609 | 0.498780 | 0.537394 / 0.500562 |
| c=0 refinement | raw | 0.004711 | 0.071948 | 0.054191 | 0.980007 | 0.970617 / 0.986655 |
| adaptive `c*` | raw | 0.006206 | 0.083616 | 0.056820 | 0.972619 | 0.962221 / 0.979909 |
| SVD32 `c≡0` | standardized | 0.177669 | 1.231523 | 0.720609 | 0.498780 | 0.537394 / 0.500562 |
| c=0 refinement | standardized | 0.005446 | 0.078055 | 0.060316 | 0.977766 | 0.967863 / 0.985130 |
| adaptive `c*` | standardized | 0.061311 | 0.937392 | 0.124334 | 0.926566 | 0.904747 / 0.948968 |

The issue's literal gate (adaptive vs SVD32, both frames, `max|c*| > 0.02`) passes; the c=0
diagnostic wins every comparison against the adaptive target. `curvdiff_stats.json` records both.

## Stage3 first-failure decomposition (24,772 rows)
| metric | candidate | graphm3 |
|---|---:|---:|
| hits | 2,259 | 2,468 |
| L1 first failures | 12,979 | 12,271 |
| L2 first failures | 7,888 | 8,104 |
| L3 first failures | 862 | 1,161 |
| full-SID first failures | 784 | 768 |
| item misses | 22,513 | 22,304 |
| L2\|L1 | 0.33113 | 0.35173 |
| L3\|L2 | 0.77926 | 0.73596 |
| full\|L3 | 0.25764 | 0.23733 |
| zero-hit share L1/L2/L3 | 0.52394 / 0.84236 / 0.87716 | — |
| `er = p_pos / p_neg` | 12.29044 | — |

## Hypotheses
- H1 (composition beats Euclidean): **REFUTED** (#542).
- H2 (curvature is the target-geometry lever; beats the c=0 control and 2,468): **REFUTED**.
  Curvature is nonzero (`0.3413`) but loses to c=0 on every metric; Stage3 is 2,259.
- H3 (a better target alone does not transfer; ≤2,468): **SUPPORTED** — the adaptive target is
  far closer to full-spectrum distances than SVD32 and still lost 209 hits.
- H4 (curvature stays near zero / gate fails): **REFUTED** — curvature is `0.32–0.34` and the
  gate against SVD32 passes.
- H5 (the stress refinement, not curvature, is the geometric source): **SUPPORTED** offline
  (`0.004711` vs `0.006206` raw; `0.005446` vs `0.061311` standardized).
- H6 (column standardization erases the curvature geometry): **SUPPORTED** — raw adaptive
  `0.006206` becomes `0.061311`; the c=0 refinement is nearly unaffected (`0.004711 → 0.005446`).

## Closing checklist
1. Production code implemented: **yes** (`curvdiff.py` in the candidate tree; trainer binds it).
2. Required tests executed: **yes** (51 + 6 mutations + four-rank smoke + admission).
3. Required training completed: **yes** (Stage2 run `stage2_289…`, Stage3 `Dec-03-2026_16-02-25`).
4. Infra boundary: the target-identity contract could not represent a second target module;
   the owner-directed minimal BUILD extension adds an optional `target_identity.json` sidecar
   (legacy `graphcoord.py` fallback unchanged) and is covered by
   `tools/stage4/tests/test_target_identity.py` (14 tests pass). No existing target, metric or
   source file was rewritten.
5. Executable remaining work: none. Stage4 PASS, R2 archived, all evidence committed and pushed.

## Status
Issue **CLOSED / COMPLETED** with a negative scientific result.
Stage2 `stage2_289b7bbad1dd46cdb70844d82d65f6bc`; Stage3 `Dec-03-2026_16-02-25` (2,259 hits);
Stage4 `audit_20261203T051726Z.json` PASS (`archive_ready=true`); R2 `r2:genrec/241/`
(51 files, ledger 256).
