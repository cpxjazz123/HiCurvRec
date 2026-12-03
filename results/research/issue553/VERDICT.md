# Issue #553 verdict — CurvDiffM4RQ (phase-two migration 2/3)

## Decision
**COMPLETED (positive, small margin).** The zero-hand-change #550 CurvDiff mechanism
transfers to the 4-ring `graphm4` target and beats its Euclidean baseline by **+7 hits**
(`2,313` vs `2,306`), while the same mechanism was `-179` on `graphm3` in #551.
H13 is SUPPORTED only in the raw manifold frame; the isotropic frame still fails against
`c=0`. H14 is REFUTED; H15 is REFUTED by the 9-line white-box diff and all gates.

## Acceptance checklist
| C | requirement | result | evidence |
|---|---|---|---|
| C1 | copy from `graphcoord/TIGER_2018_graphm4_rq`, provenance, zero-hand-change diff | PASS | `PROVENANCE.json`: baseline commit `1165c4ed2`, added `curvdiff.py`/`curvdiff_reference.py`/sidecar/two tests, only `train_rqvae.py` changed; `curvdiff.py` differs from #550 in **9** lines |
| C2 | 8 core files byte-identical; target sidecar bound | PASS | `graphcoord.py`, `graphcoord_reference.py`, `graphm4.py`, `graphm4_reference.py`, `model/` byte-identical; `target_identity.json`; `train_rqvae.py` binds `CV.TARGET_REL/SHA256` |
| C3 | gradcheck, continuity, zero-curvature, isotropic, synthetic tree/sphere, same-degree control, gradient path, zero-weight | PASS | 54 tests, `tests_r1.log` |
| C4 | real graphm4 build, coverage, three-way raw/isotropic audit, `c*` | PASS | target sha `b04467a7...27bd`, digest `5701071e...01d6`, valid 9,755 / masked 167 / coverage `0.9831687159846805`; `curvdiff_stats.json` |
| C5 | mutations + four-rank gloo smoke | PASS | `tests_r1.log`; `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| C6 | four-card DDP, global batch 4096, 1000 epochs, seed 42 | PASS | `stage2_a6625d9d8e24424eaefe235861f57dab`, exit 0; four ranks; collision `0.04162467`; SID sha `412fdb16...e29d`; `export_manifest.differing_items=0` |
| C7 | SID gate | PASS | `stage3_start`: allow; collision `0.0416<0.40`, quant_error `0.0797389`, effective_rank `7.94847` |
| C8 | four-card T5 150 epochs, beam 20, same-run trace | PASS | `Dec-03-2026_18-13-18`, 150 epochs, world 4; `test_final.json` sha `5d38aebd...dc5`; trace sha `241d7635...fe4`; `rank_mismatches=0` |
| C9 | Stage4 PASS, archive_ready, R2 | PASS | `results/research/stage4/audits/audit_20261203T072214Z.json`: verdict PASS, archive_ready true, issues []; `r2:genrec/246/` 52 files; ledger `results/research/issue139/r2_ledger.json` key 246 |
| C10 | report and close | PASS | this file + `RUN_LOG.md` + close comment |

## Headline paired result (same 24,772 test rows)
| reference | hits | R@10 | paired hit difference | pp |
|---|---:|---:|---:|---:|
| **this candidate** | **2,313** | **0.09337154852252544** | — | — |
| #495 graphm4 | 2,306 | 0.09308897141934443 | **+7** | +0.02826 |
| #488 graphm3 | 2,468 | 0.09962861295010496 | -155 | -0.62571 |
| #501 graphwedge | 2,451 | 0.09894235427095108 | -138 | -0.55708 |
| #550 graphwedge_curvdiff | 2,453 | 0.09902309058614565 | -140 | -0.56515 |
| #551 graphm3_curvdiff2 | 2,289 | 0.09240271274019053 | +24 | +0.09688 |
| base_rq | 2,093 | 0.08449055385112224 | +220 | +0.88810 |
| R2 163 | 2,550 | 0.10293880187308252 | -237 | -0.95673 |
| R2 123 | 2,566 | 0.1035846923946391 | -253 | -1.02131 |

Against graphm4: candidate-only rows 460, reference-only 453, net +7; R@5
`0.07564992733731632`, nDCG@10 `0.07018534067424456`, item hits 2,313.

## Layer decomposition
| first failure | candidate | graphm4 | delta |
|---|---:|---:|---:|
| L1 | 13,103 | 11,932 | +1,171 (worse) |
| L2 | 7,502 | 8,461 | -959 (better) |
| L3 | 1,040 | 1,288 | -248 (better) |
| 4th code / full SID | 814 | 785 | +29 (worse) |
| item hit | 22,459 | 22,466 | -7 |

Conditional survival: L2|L1 `0.3571000` vs `0.3410436` (**+1.606 pp**), L3|L2
`0.7504200` vs `0.7058689` (**+4.455 pp**), full|L3 `0.2603134` vs `0.2539631`
(**+0.635 pp**). Zero-hit shares: L1 `0.528944`, L2 `0.831786`, L3 `0.873769`,
full SID `0.906628`. L1 mean rank `43.36` (median 22; `<20` share `0.4736`) versus
graphm4 `39.00` / 18 / `0.5199`. `er = 13.577299` (`l1_positive_hit_rate
0.0782335`, `l1_negative_hit_probability 0.00576208`).

## Target geometry (real graphm4 build)
- `c* = [0.0604450, 0.3088016, 0.0694312, 0.5151097]`, max `0.5151097`; distinctly
  different from graphm3 `[0.5917,0.5433,0.5109,0.3813]` and wedge mixed
  `[-0.3187,+0.6222,+0.6609,+0.6451]`.
- Held-out raw log distortion: adaptive `0.00673974` < c=0 `0.00762737` < SVD32
  `0.07126150`; isotropic: adaptive `0.05602928` > c=0 `0.00782762` (and > SVD32
  `0.07159437` by a small margin); gate `beats_c0_raw=true`, `beats_c0_iso=false`.
- coverage `0.9831687159846805`; target SHA `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd`;
  content digest `5701071e720d143e24a47fa31bf7f392fd13523967324cfdaf64df191ea101d6`.

## Stage2
Run `stage2_a6625d9d8e24424eaefe235861f57dab`, four cards, exit 0, 1,000 epochs.
SID sha `412fdb16f3bc1651506ad5169d4c1a1ed0c5b7c7452b32029ba1f75abd10e29d`;
collision `0.04162467244507151`; distinct L3 triples `9,509`; refinement gain
`0.9031368` bits; occupancy `[247,256,256]`; `l1_hard_er=13.577299`;
`audit_loss=0.09117365628480911`; `audit_swap_delta=5.079805850982666e-05`;
head sha `c19b9ac2...e07b`; checkpoint sha `77f353df...a9cf0`.
`export_manifest.json` reports `differing_items=0`, `same_l1=1.0`, `same_l3=1.0`.

## Root cause and knowledge
- H13: **SUPPORTED marginally** — graphm4 Stage3 `2,313 > 2,306`; the raw curvature
  fit beats c=0. The isotropic frame still fails, so "Euclidean headroom" is not a
  complete explanation; the raw manifold is the useful frame.
- H14: **REFUTED** — the zero-hand-change mechanism is not wedge-only; it transfers
  to graphm4 with +7.
- H15: **REFUTED** — no implementation defect: 9-line diff, 54 tests, raw/isotropic
  gates, smoke, Stage4 PASS.
- New knowledge: cross-motif transfer is target- and frame-dependent. `graphm4` yields
  the first positive phase-two transfer (+7), while `graphm3` is negative (-179); the
  curvature vector is target-specific; the raw and isotropic frames must be reported
  separately.

## Close checks (§6.4)
1. Production code implemented: **yes** (`curvdiff.py` in the candidate and the Stage2
   source snapshot; no reference implementation).
2. Necessary tests executed: **yes** (54 passed; gradcheck/continuity/topology/mutations;
   four-rank smoke; Stage4 audit).
3. Required training completed: **yes** (Stage2 1,000 epochs; Stage3 150 epochs;
   checkpoints, SID, test_final, trace).
4. Infra boundary: **yes**, `FROZEN`; no edits to `tools/iteration/`, Stage2 framework,
   `assets/`, or the Stage3 entry. Only the candidate tree, its tests and the issue
   evidence were added.
5. Remaining executable tasks: **no** (C1–C10 complete).

## Reproduction commands
```bash
python3 results/research/issue553/build_target.py                 # 3.10, target
python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq/tests -q
# stage2_start source_dir=stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq
# stage3_start item_sids=<run>/result/item_sids.json
python3.9 results/research/issue553/analyze_stage3.py
# stage4_audit arm=TIGER_2018_graphm4_curvdiff_rq generation=Dec-03-2026_18-13-18
python3.9 results/research/issue139/upload_stage3.py TIGER_2018_graphm4_curvdiff_rq \
  --generation results/stage3_T5Train/TIGER_2018_graphm4_curvdiff_rq/logs/Amazon_2018_Instruments/Dec-03-2026_18-13-18
```
