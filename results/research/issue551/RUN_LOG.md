# Issue #551 run log — CurvDiffM3v2RQ (phase-two migration 1/3)

## Mode
`FROZEN`: the mechanism and constants are #550's, only the motif source and target identity move to
`graphm3.motif_matrix`; the #488 baseline is read-only.

## Copy source
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; candidate
`stage2_RQ-VAE/TIGER_2018_graphm3_curvdiff2_rq`.

## Acceptance checklist
C1 provenance; C2 seven core files byte-identical + `curvdiff.py` + sidecar; C3 gradcheck/tests;
C4 real graphm3 build, coverage 0.7913727071, three-way audit; C5 mutations + smoke; C6 Stage2;
C7 SID gate; C8 Stage3; C9 Stage4/R2; C10 report vs graphm3 2,468, #545 2,259, #550 2,453,
base_rq 2,093, R2 163 2,550, R2 123 2,566 and cross-motif curvature; C11 next migrations.

## Status
- [x] read/mode/copy
- [ ] tests + target
- [ ] Stage2
- [ ] Stage3
- [ ] Stage4/R2
- [ ] report/close

## Stage3 result
- generation `Dec-03-2026_17-27-11`; `test_R@10 = 0.09240271274019053` (**2,289 hits**),
  `test_R@5 = 0.0775472307`; test sha `23701fff…`; trace sha `db2598bf…`.
- Paired: graphm3 −179, graphwedge −162, #550 −164, #545 +30, base_rq +196, R2 163 −261,
  R2 123 −277.
- First failures L1/L2/L3/4th = 12,389 / 8,230 / 960 / 904; L2|L1 0.33538, L3|L2 0.76884,
  full|L3 0.28312; er 11.63474.
- Stage4 `audit_20261203T063622Z.json` PASS; R2 `r2:genrec/244/` (52 files, ledger 259).
- Negative: the zero-hand-change mechanism does not transfer to the low-Euclidean-distortion
  graphm3 motif; the isotropic frame is c=0-favoured and Stage3 is 179 below the baseline.
