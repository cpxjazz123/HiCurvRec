# Issue #509 verdict — readout-only product H×E×S manifold with relational distillation

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_c83ab6cb53bd4c0c8c7f426f7e9f19da` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `3ab7266fae76f4f4244bc98167b232794be7737a43dc6962ddc573a235b8bc72` |
| SID gate | `allow=true`; collision `0.042431`, quant `0.066524`, rank `5.673`, warnings `[]` |
| occupancy | `250 / 255 / 256`; `l1_hard_er = 17.907`; L3 collision `0.042431` |
| Stage3 generation | `Dec-03-2026_01-39-26`, 150/150 epochs, four ranks, beam 20 |
| Recall@5 / @10 | `0.07056353948005813` / `0.08481349911190053` (2,101 hits) |

## Paired differences (same rows)

| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| `base_rq` (R2 119) | 2,093 | **+8** | +0.032 |
| `graphm3` (R2 197, core control) | 2,468 | **−367** | **−1.482** |
| `#507` `graphm3_curv2` (R2 214) | 2,318 | −217 | −0.876 |
| `graphm3_curv` (#505) | 2,237 | −136 | −0.549 |
| `graphwedge` | 2,451 | −350 | −1.413 |
| `graphm3w` | 2,427 | −326 | −1.316 |
| `graphm4` | 2,306 | −205 | −0.828 |
| `graphm34` | 2,326 | −225 | −0.908 |
| `graphffl` | 2,304 | −203 | −0.820 |
| `graphrecip` | 2,132 | −31 | −0.125 |
| R2 163 (`graphcoord`) | 2,550 | −449 | −1.813 |
| R2 123 (`beh_rq`) | 2,566 | −465 | −1.877 |

Failure decomposition: first failures `L1 11,862 / L2 9,468 / L3 663 / full 678`;
conditional `L2|L1 = 0.2666`, `L3|L2 = 0.8074`, `full|L3 = 0.2440`;
zero-hit share `L1 0.4788 / L2 0.8611 / L3 0.8878 / full 0.9152`;
`er = 17.907` (`p_pos 0.10875`, `p_neg 0.006073`).
Catalogue: `L2 6,237`, `L3 9,501`, gain `0.9011` bits,
entropy `[7.5124, 12.2780, 13.1790]`.

## Mechanism state at the endpoint

| quantity | value |
|---|---|
| gate `(w_H,w_E,w_S)` | `0.3250 / 0.3175 / 0.3575` |
| curvatures `(c_-,c_+)` | `0.14641 / 0.10342` (sectional `−0.1464 / +0.1034`) |
| relational loss (epoch 501 → 751 → 1000) | `0.2806 → 0.0125 → 0.00726` |
| pointwise coord loss (same) | `0.0603 → 0.0584 → 0.0539` |
| point audit / swap Δ | `0.064671 / +1.686e-4` |
| relational audit / swap Δ | `0.010106 / +1.044e-4` |
| compressed radii H (mean/median/q95/max) | `0.2848 / 0.2350 / 0.6293 / 1.3704` |
| compressed radii E | `0.2950 / 0.1916 / 0.8031 / 2.1235` |
| compressed radii S | `0.1623 / 0.1313 / 0.3725 / 0.9493` |

Both audits are bounded and both swap deltas are positive, so the declared
geometry is implemented and optimised: the relational objective collapses by
~39× and the gate/curvature do move away from their uniform/`0.125` start
(the sphere factor ends highest, the hyperbolic curvature becomes more
negative). The bounded domains hold: compressed radii are far inside
`R_max = 2`, no `sinh` explosion, and `s_iso` is not part of this design.

## Answers

- **Root cause H48 (VQ distortion)**: resolved structurally. The Euclidean VQ
  stack is untouched and the codebook is healthier than `graphm3`
  (occupancy `250` vs `239`, collision `0.0424` vs `0.0713`, hard ER `17.91`
  vs `13.44`). The failure is not codebook collapse.
- **Root cause H49 (heavy tail)**: resolved; the log-radial target compression
  plus bounded curvature/radii keeps every audit finite and positive.
- **Mechanism H50**: **REFUTED**. The same-motif comparison loses 367 hits
  (−1.48 pp) versus `graphm3` and is indistinguishable from the content-only
  baseline (+8 hits); the product manifold does not pay off.
- **Null H51**: REFUTED — the relational term substantially changes the SID
  layout and the Stage3 outcome (it is not a no-op); the change is harmful.
- New **H52 SUPPORTED**: fitting pairwise motif distances in the readout with
  `λ_rel = 1` competes with the pointwise coordinate regression and reshapes
  the encoder's STE signal in a way that fragments L2 prefixes
  (`6,237` vs `5,671` distinct L2; `L2|L1 = 0.2666` vs `0.3490`) and loses
  recommendation hits, despite a better L3 collision.

## Knowledge increment

Bounded, scale-free product geometry is *implementable and fit-able* on this
target — the relational loss goes to 0.007 and the gate prefers the sphere —
but relational alignment of the readout is net-negative for next-item recall.
The first-generation failure was therefore not only the VQ-metric coupling:
decoupling the geometry from the quantizer fixes the codebook, yet the
geometry-supervised readout still loses ~1.5 pp to the Euclidean readout.
Per the issue's stage-two condition ("一旦成立 … 迁移至 graphwedge/m4/ffl"),
the cross-motif transfer stage does not start.

## Verification

Stage4 `PASS` / `archive_ready=true` / `issues=[]`
(`results/research/stage4/audits/audit_20261202T145006Z.json`); replay
13/13 PASS from the generation directory; R2 six-piece `r2:genrec/216/`
(52 files). Tests 53 passed, mutations A–D caught, four-rank smoke `DDP_OK`.
