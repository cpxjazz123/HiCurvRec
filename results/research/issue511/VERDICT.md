# Issue #511 verdict — signed product Möbius residual quantization (`graphm3_mobiusprod`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_d3e14557bb6848da8385cc9bd501be12` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `8987679ed43c2f36607d07c1ee1b3602538cebcbe8813a86bbc8b2e97d5ea1e9` |
| SID gate | `allow=true`; collision `0.079419`, quant `0.059838`, rank `4.127`, warnings `[]` |
| occupancy | `230 / 256 / 256`; `l1_hard_er = 16.550`; L3 collision `0.079419` |
| Stage3 generation | `Dec-03-2026_02-39-16`, 150/150 epochs, four ranks, beam 20 |
| Recall@5 / @10 | `0.07577103181010819` / `0.09345228483772` (2,315 hits) |

## Paired differences (same rows)

| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| `base_rq` (R2 119) | 2,093 | **+222** | +0.896 |
| `graphm3` (R2 197, core control) | 2,468 | **−153** | **−0.617** |
| `#507` `graphm3_curv2` (R2 214) | 2,318 | −3 | −0.012 |
| `#505` `graphm3_curv` | 2,237 | +78 | +0.315 |
| `#509` `graphm3_prodcurv` (R2 216) | 2,101 | +214 | +0.864 |
| `graphwedge` / `graphm3w` | 2,451 / 2,427 | −136 / −112 | −0.549 / −0.452 |
| `graphm4` / `graphm34` / `graphffl` | 2,306 / 2,326 / 2,304 | +9 / −11 / +11 | +0.036 / −0.044 / +0.044 |
| `graphrecip` | 2,132 | +183 | +0.739 |
| R2 163 (`graphcoord`) | 2,550 | −235 | −0.949 |
| R2 123 (`beh_rq`) | 2,566 | −251 | −1.013 |

Failure decomposition: first failures `L1 12,504 / L2 7,790 / L3 1,315 / full 848`;
conditional `L2|L1 = 0.3650`, `L3|L2 = 0.7063`, `full|L3 = 0.2681`;
zero-hit share `L1 0.5048 / L2 0.8192 / L3 0.8723 / full 0.9065`;
`er = 16.550` (`p_pos 0.11408`, `p_neg 0.006893`).
Catalogue: `L2 5,541`, `L3 9,134`, gain `1.0825` bits,
entropy `[7.4515, 11.9950, 13.0775]`; audit `0.044990` / swap Δ `+6.42e-5`.

## Curvature state

| epoch | `c = (c₁,c₂,c₃,c₄)` |
|---|---|
| 1–500 | `(0,0,0,0)` (cold ramp, α untouched by construction) |
| 501 | `[−1.20e-4, −1.51e-4, −2.09e-4, −1.38e-4]` |
| 550 | `[−5.68e-5, −6.47e-5, −7.25e-5, −6.70e-5]` |
| 750 | `[−3.01e-5, −2.96e-5, −3.10e-5, −2.20e-5]` |
| 1000 | `[−4.33e-6, −4.84e-6, −3.15e-6, −4.69e-6]` |

Tangent radii (final, mean/max): `0.163/1.588`, `0.173/1.328`,
`0.163/1.245`, `0.185/1.600`; manifold radii equal the tangent radii to
`1e-6` because `|c| < 5e-6`. All bounded, no boundary contact.

## Answers

- **H48/H52 (structural)**: confirmed again. The Euclidean selection stack
  keeps a healthy codebook (`230/256/256`, ER `16.55`), and no pairwise loss
  competes with the pointwise Huber (audit `0.044990`, comparable to
  `graphm3`'s `0.045208`).
- **H53 (recurrence geometry preserves the codebook)**: SUPPORTED — the
  codebook does not collapse, but it is slightly worse than `graphm3`
  (occupancy 230 vs 239, collision 0.0794 vs 0.0713), not better.
- **H54 (zero-curvature bitwise degeneration)**: SUPPORTED by the unit tests
  (values and gradients within `1e-6`; primitives are exactly identity at
  `c=0`). In the real run the `a(0)=7.3e-12` float32 residue perturbs the
  KMeans initialization enough that the SID layout differs completely from the
  historical `graphm3` run despite the equivalent math.
- **H55 (positive gain)**: **REFUTED** — `−153` hits versus `graphm3`.
- **H56 (null: neutral reproduction)**: **REFUTED** as stated — the run is not
  a reproduction (different layout, `−153`), but the geometry is numerically
  zero, so the gap is layout sensitivity rather than an effect of curvature.
- New **H57 SUPPORTED**: under the frozen cold-ramp + reconstruction/pointwise
  Huber drive, the four signed curvature parameters are effectively
  unidentifiable: they peak at `2e-4` and decay to `5e-6`, and the
  tangent-space output loss cannot distinguish `c` from `−c` (the synthetic
  direction test showed that only intermediate-residual targets identify the
  sign). The declared adaptive curvature never activates.

## Knowledge increment

A mathematically safe product Möbius recurrence can be implemented without
codebook distortion, but with this supervision it degenerates to the Euclidean
stack: `|c| < 5e-6` at the endpoint, and the SID layout differs from the
historical `graphm3` run only through initialization rounding, costing 153
hits without any geometric effect. Positive-gain condition for the cross-motif
stage is unmet; per the issue, stage two does not start. Any future attempt
must first make curvature identifiable (e.g., a loss that acts on the
intermediate Möbius residuals, or a curvature prior that prevents decay), not
re-tune the ramp.

## Verification

Stage4 `PASS` / `archive_ready=true` / `issues=[]`
(`results/research/stage4/audits/` latest report); replay 13/13 PASS from the
generation directory; R2 six-piece `r2:genrec/218/` (53 files). Tests 52
passed, mutations A–D caught, four-rank smoke `DDP_OK`. One engineering fault
(shared curvature graph across batches) was found at epoch 501 of the first
dispatch, fixed with a regression test, and the corrected run is the single
formal run.
