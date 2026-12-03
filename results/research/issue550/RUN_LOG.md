# Issue #550 run log — CurvDiffWedgeRQ

## Issue
`gh issue view 550`; body sha256 `2959c8ecdb553b837be37afa6980817ceaa56b9115dad8a8828e5d4763bbe2d4`.

## Mode
`FROZEN`: only the candidate mechanism (`curvdiff.py`, tests, target builder) and issue records
change; public framework and the #501 baseline are read-only. The `target_identity.json` sidecar
mechanism was already merged in `e98b4f40fb`.

## Copy source
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; candidate
`stage2_RQ-VAE/TIGER_2018_graphwedge_curvdiff_rq`.

## Acceptance checklist (verbatim)
| id | condition |
|---|---|
| C1 | copy provenance: baseline Git SHA, file hashes, diff, frozen input SHAs |
| C2 | `model/*`, `graphcoord.py`, `graphwedge.py` byte-identical; new `curvdiff.py` + sidecar; trainer loads the offline target |
| C3 | gradcheck <1e-5 for α/Y at c=-0.3,0,±1e-6,+0.3; general two-point C¹; zero-curvature equivalence; geometry identities; isotropic invariance; synthetic tree/sphere sign probes beating c=0; same-degree and zero-weight |
| C4 | real wedge build, three-way audit (SVD32 / c=0 / adaptive) raw and isotropic, c*, coverage `0.9990929248135456`, target SHA |
| C5 | mutations and four-rank gloo smoke |
| C6 | Stage2 four ranks, 1000 epochs, global 4096, seed 42; SID/export metrics, audit loss, curvature/held-out audits |
| C7 | SID admission gate |
| C8 | Stage3 four ranks, 150 epochs, beam 20, same-run trace |
| C9 | Stage4 PASS via the sidecar, R2 archive + ledger |
| C10 | report R@10 and paired differences vs graphwedge 2,451, graphm3 2,468, base_rq 2,093, R2 163 2,550, R2 123 2,566; first failures from `reference_summary.graphwedge` (L1 12,807 / L2 7,965 / L3 887 / 4th 662 / 0.3343 / 0.7783), zero-hit shares, er |
| C11 | if hits > 2,451, migrate the identical mechanism to graphm3/m4/ffl |

## Status
- [x] issue read, mode fixed, checklist
- [ ] diagnosis/contract (written)
- [ ] implementation + gradcheck + target
- [ ] Stage2
- [ ] Stage3
- [ ] Stage4 + R2
- [ ] report/close

## Implementation verification
- `torch.autograd.gradcheck` for `block_distance` and the full loss at `c=-0.3,0,±1e-6,+0.3`:
  all True (max error <1e-5).
- 50 candidate tests pass; the detached-gradient mutation is rejected by gradcheck; the
  near-zero general-two-point branch is continuous (<1e-4); the isotropic frame preserves log
  distortion and relative error with the exact refitted gamma (1e-9).
- Synthetic probes: 31-node tree adaptive `0.007123` < c=0 `0.018790`, `c=[-0.533,+0.224,0,0]`;
  24-point sphere adaptive `0.000218` < c=0 `0.004359`, `c=[+0.110,+0.176,0,0]`.

## Target (real wedge G)
- `results/research/issue550/motif_wedge_curvdiff_coords.npz`
  sha `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`;
  digest `95267f568521dc31456b6741ab4788efd785c861fb5737a345b81f92bfb03868`;
  coverage `0.9990929248135456` (9,913 valid, 9 masked).
- `c* = [-0.3187, +0.6222, +0.6609, +0.6451]`; dynamic scales `[0.8213,0.9957,0.9963,0.9961]`;
  isotropic `sd=0.954871`.
- Held-out (26,213 pairs), raw frame: SVD32 `0.047605/0.339857`, c=0 `0.008128/0.096691`,
  adaptive `0.004835/0.070166` (Spearman 0.955869; local 0.975055, global 0.923464).
- Isotropic frame: SVD32 `0.048697/0.348387`, c=0 `0.008280/0.097952`,
  adaptive `0.042330/0.332881`. Gate vs SVD32 passes in both frames; adaptive beats c=0 in the
  raw manifold frame, not in the isotropic Euclidean frame (diagnostic recorded).

## Stage2
- run `stage2_146647a086b947718b29304efbc852d1`, exit 0, four ranks, 1000 epochs, global 4096.
- collision `0.033763` (catalogue `0.033864`), occupancy `252/256/256`, max buckets `153/191/82`.
- `audit_loss 0.223158` (wedge baseline `0.2122`), `audit_swap_delta 4.832e-05`,
  `l1_hard_er 14.01552`, positive hit rates `0.084612/0.022041/0.018408`.
- SID sha `372bf19fd04d07ec5c4191fd98406c3aee7f7d66a4e6d18a6ce6258feec5d978`; layered record
  copied to `results/stage2_RQ-VAE/TIGER_2018_graphwedge_curvdiff_rq/stage2_metrics/`.

## Stage3
- dispatched pid 149817; generation `Dec-03-2026_16-49-25`; collision gate 0.0339 < 0.40
  (quant_error 0.1092 and effective rank 9.63 are warnings, not refusals).

## Stage3 result
- generation `Dec-03-2026_16-49-25`; 150 epochs, four ranks, beam 20.
- `test_R@10 = 0.09902309058614565` (**2,453 hits**), `test_R@5 = 0.0807363152`,
  `test_ndcg@10 = 0.0737644126`; `test_final.json` sha `7d976ae3…`; trace sha `a6c9be99…`.
- Paired: graphwedge **+2**, graphm3 −15, #545 +194, #542 +141, R2 163 −97, R2 123 −113,
  base_rq +360.
- First failures L1/L2/L3/4th = 13,179 / 7,854 / 507 / 779; L2|L1 0.32252, L3|L2 **0.86440**,
  full|L3 0.24103; `er = 14.01552`.
- Stage4 `audit_20261203T055902Z.json` PASS, `archive_ready=true`; R2 `r2:genrec/242/`
  (51 files, ledger 257).

## C11
2,453 > 2,451: phase one achieved. The identical-mechanism migration to graphm3/m4/ffl is the
next three-arm phase and is recorded as the phase-two program, not part of this phase-one run.
