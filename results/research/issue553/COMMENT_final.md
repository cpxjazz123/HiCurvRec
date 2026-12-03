# Issue #553 closed — CurvDiffM4 transfers to graphm4 (+7)

**Verdict: COMPLETED (positive, small margin).** The zero-hand-change #550 CurvDiff
mechanism migrates to the 4-ring `graphm4` target and beats its Euclidean baseline on the
same 24,772 test rows: **2,313 hits / R@10 0.09337155** vs graphm4 **2,306 / 0.09308897**
(**+7 hits, +0.02826 pp**). The paired graphm4 swap is 460 candidate-only vs 453
reference-only. This is the first positive phase-two migration; #551 on `graphm3` was
`-179`.

## Evidence
- Mechanism: `stage2_RQ-VAE/TIGER_2018_graphm4_curvdiff_rq/curvdiff.py` differs from #550
  in exactly **9 lines** (motif import, target identity, matrix-call arity); `PROVENANCE.json`
  records the graphm4 baseline commit `1165c4ed2` and the byte-identical 8 core files.
- Target: `results/research/issue553/motif_m4_curvdiff_coords.npz`
  sha256 `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd`,
  digest `5701071e720d143e24a47fa31bf7f392fd13523967324cfdaf64df191ea101d6`,
  coverage `0.9831687159846805` (9,755 valid / 167 masked); `c* =
  [0.0604450,0.3088016,0.0694312,0.5151097]`.
- Target geometry: raw adaptive `0.00673974` < c=0 `0.00762737` < SVD32 `0.07126150`;
  isotropic adaptive `0.05602928` > c=0 `0.00782762` (gate `beats_c0_iso=false`).
- Stage2 `stage2_a6625d9d8e24424eaefe235861f57dab`: collision `0.04162467`,
  SID sha `412fdb16...e29d`, `audit_loss=0.09117366`, `l1_hard_er=13.57730`,
  occupancy `[247,256,256]`, export `differing_items=0`.
- Stage3 `Dec-03-2026_18-13-18`: R@5 `0.07564993`, nDCG@10 `0.07018534`, 150 epochs,
  four ranks, beam 20; `test_final.json` sha `5d38aebd...dc5`, trace sha
  `241d7635...fe4`, `rank_mismatches=0`.
- Failures: L1/L2/L3/4th `13,103 / 7,502 / 1,040 / 814`; conditional L2|L1
  `0.35710` (+1.606 pp vs graphm4), L3|L2 `0.75042` (+4.455 pp), full|L3 `0.26031`
  (+0.635 pp); `er=13.57730`.
- Paired vs other references: graphm3 `-155`, graphwedge `-138`, #550 `-140`,
  #551 `+24`, base_rq `+220`, R2 163 `-237`, R2 123 `-253`.
- Stage4 `audit_20261203T072214Z.json`: PASS, `archive_ready=true`, `issues=[]`;
  R2 `r2:genrec/246/` (52 files), ledger key 246.

## Knowledge
H13 **SUPPORTED marginally** (raw-frame transfer; Stage3 +7; isotropic frame still fails);
H14 **REFUTED** (not wedge-only); H15 **REFUTED** (no implementation defect). The
studied mechanism is target- and frame-dependent, not universally positive.

Commits: code `65a78c71ce`, docs `2e65a68ee0`, R2 ledger `5f3c8daf17`.
