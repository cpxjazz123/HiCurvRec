# Issue #513 verdict — signed Gyro-Linear head + decoder first layer (`graphm3_gyrocurv`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_c09ffdc7bd2f47eaaa2502d9670df725` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `38db6a6f98ecc576816203ca946fcc94e9bddad0116794e9dfbf7117474055db` |
| SID gate | `allow=true`; collision `0.076194`, quant `0.058321`, rank `4.091`, warnings `[]` |
| occupancy | `245 / 256 / 256`; L3 collision `0.076194`; `l1_hard_er = 11.768` |
| Stage3 generation | `Dec-03-2026_03-23-16`, 150/150 epochs, four ranks, beam 20 |
| Recall@5 / @10 | `0.07435814629420313` / `0.09107056353948006` (2,256 hits) |

## Paired differences (same rows)

| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| `base_rq` (R2 119) | 2,093 | **+163** | +0.658 |
| `graphm3` (R2 197, core control) | 2,468 | **−212** | **−0.856** |
| `#505` `graphm3_curv` | 2,237 | +19 | +0.077 |
| `#507` `graphm3_curv2` (R2 214) | 2,318 | −62 | −0.250 |
| `#509` `graphm3_prodcurv` (R2 216) | 2,101 | +155 | +0.626 |
| `#511` `graphm3_mobiusprod` (R2 218) | 2,315 | −59 | −0.238 |
| `graphwedge` / `graphm3w` | 2,451 / 2,427 | −195 / −171 | −0.787 / −0.690 |
| `graphm4` / `graphm34` / `graphffl` | 2,306 / 2,326 / 2,304 | −50 / −70 / −48 | −0.202 / −0.283 / −0.194 |
| `graphrecip` | 2,132 | +124 | +0.501 |
| R2 163 (`graphcoord`) | 2,550 | −294 | −1.187 |
| R2 123 (`beh_rq`) | 2,566 | −310 | −1.252 |

Failure decomposition: first failures `L1 12,460 / L2 7,829 / L3 1,398 / full 829`;
conditional `L2|L1 = 0.3641`, `L3|L2 = 0.6882`, `full|L3 = 0.2687`;
zero-hit share `L1 0.5030 / L2 0.8190 / L3 0.8755 / full 0.9089`;
`er = 11.768` (`p_pos 0.08946`, `p_neg 0.007601`).
Catalogue: `L2 5,601`, `L3 9,166`, gain `1.0766` bits,
entropy `[7.3967, 12.0102, 13.0867]`; audit `0.045442` / swap Δ `+6.42e-5`.

## Curvature state

| epoch | `c = (c₁,c₂,c₃,c₄)` |
|---|---|
| 1–500 | `(0,0,0,0)` (cold path, `F.linear`, α untouched) |
| 501 | `[+5.63e-4, −9.23e-5, −1.37e-3, −5.46e-4]` |
| 550 | `[−1.64e-4, +3.08e-4, −1.57e-4, +1.61e-4]` |
| 750 | `[−1.83e-4, −7.98e-4, +1.03e-4, +6.85e-5]` |
| 1000 | `[−4.87e-6, −3.13e-6, −1.06e-6, −3.28e-6]` |

Normalized radii (τ=0.2) mean `0.80–0.88`, max `5.6–7.4`; effective bending
angle `s·r_eff` mean `0.0009–0.0018`, max `0.0124`. The compression bound
holds; the geometry is active but infinitesimal at the endpoint.

## Answers

- **H48/H52**: hold. The Euclidean VQ/KMeans is untouched and reaches the best
  L1 occupancy of the whole series (`245`) and the best `L2|L1` (`0.3641`),
  while the loss remains purely pointwise (audit `0.045442`, `graphm3`
  `0.045208`).
- **H58**: resolved by construction — there is no `exp0/log0` loop, so no
  left-cancellation path exists.
- **H59**: resolved — `a(0)=0.0` exactly and the cold path is bitwise
  `F.linear`; the zero-curvature stack equals `graphm3` in values and
  gradients.
- **H60**: **REFUTED** — `−212` hits versus `graphm3`.
- **H61** (neutral): **REFUTED** — a different layout, not a reproduction.
- **H62**: **SUPPORTED** — curvature peaks at `1.4e-3` then decays to `~3e-6`
  by epoch 1000 despite `weight_decay=0` and `lr=5·LR`; the drive's own
  gradient prefers zero curvature.
- **H63**: **SUPPORTED** — the required `c*=±0.3` sign recovery fails in 0/20
  seeds: the even compression makes `d(c)` U-shaped, so negative-curvature
  targets converge to positive `c` from `α=0` (`sign_probe.log`). The local
  `α=0` derivative test passes, but finite-amplitude sign identifiability does
  not hold for the specified constants.

## Knowledge increment

Four generations of readout/VQ curvature now all lose to the Euclidean motif
baseline (0.099629): −150 (#507), −367 (#509), −153 (#511), −212 (#513). Even
with the self-cancelling loop removed, exact-zero degeneration, shared
decoder/readout geometry, `weight_decay=0` and 5× LR, the pointwise
reconstruction+Huber drive pushes curvature to zero; and the specified
compression makes finite curvature sign-unidentifiable. The reusable asset is
the untouched Euclidean stack, which reaches 245 L1 occupancy and `L2|L1
0.3641`. The issue's stage-two condition (positive gain vs `graphm3`) is not
met, so cross-motif transfer does not start; further readout-geometry rounds
are not justified without a supervision signal that actually rewards curvature.

## Verification

Stage4 `PASS` / `archive_ready=true` / `issues=[]`; replay 13/13 PASS from the
generation directory; R2 six-piece `r2:genrec/220/` (52 files). Suite 53
passed; mutations A–D caught; four-rank gloo `DDP_OK`; the first dispatch's
rank-0 diagnostics all-reduce deadlock was fixed with a regression test before
the formal run.
