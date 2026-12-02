# Issue #517 verdict — corrected monotone Gyro-Linear (`graphm3_gyrocurv2`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_8b291751541e4685a847cc199ab87645` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `7e1baa84fdbbc62e8a6d06af75de8b853fdca9466b900016165bd8196172df62` |
| SID gate | `allow=true`; collision `0.077807`, quant `0.060806`, rank `4.324`, warnings `[]` |
| occupancy | `233 / 256 / 256`; `l1_hard_er = 12.877` |
| Stage3 generation | `Dec-03-2026_04-08-24`, 150/150 epochs, four ranks, beam 20 |
| Recall@5 / @10 | `0.07665913127724851` / `0.09607621508154368` (2,380 hits) |

## Paired differences (same rows)

| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| `base_rq` (R2 119) | 2,093 | **+287** | +1.159 |
| `graphm3` (R2 197, core control) | 2,468 | **−88** | **−0.355** |
| `#505` `graphm3_curv` | 2,237 | +143 | +0.577 |
| `#507` `graphm3_curv2` (R2 214) | 2,318 | +62 | +0.250 |
| `#509` `graphm3_prodcurv` (R2 216) | 2,101 | +279 | +1.126 |
| `#511` `graphm3_mobiusprod` (R2 218) | 2,315 | +65 | +0.262 |
| `#513` `graphm3_gyrocurv` (R2 220) | 2,256 | **+124** | +0.501 |
| `graphwedge` / `graphm3w` | 2,451 / 2,427 | −71 / −47 | −0.287 / −0.190 |
| `graphm4` / `graphm34` / `graphffl` | 2,306 / 2,326 / 2,304 | +74 / +54 / +76 | +0.299 / +0.218 / +0.307 |
| `graphrecip` | 2,132 | +248 | +1.001 |
| R2 163 (`graphcoord`) | 2,550 | −170 | −0.686 |
| R2 123 (`beh_rq`) | 2,566 | −186 | −0.751 |

Failure decomposition: first failures `L1 12,212 / L2 7,988 / L3 1,335 / full 857`;
conditional `L2|L1 = 0.3640`, `L3|L2 = 0.7080`, `full|L3 = 0.2648`;
zero-hit share `L1 0.4930 / L2 0.8154 / L3 0.8693 / full 0.9039`;
`er = 12.877` (`p_pos 0.09410`, `p_neg 0.007307`).
Catalogue: `L2 5,511`, `L3 9,150`, gain `1.0832` bits,
entropy `[7.4295, 12.0001, 13.0833]`; audit `0.044212` / swap Δ `+6.35e-5`
(the best audit loss of the series; `graphm3` `0.045208`).

## Curvature state (the fix works)

| epoch | `c = (c₁,c₂,c₃,c₄)` |
|---|---|
| 1–500 | `(0,0,0,0)` (cold path, `F.linear`, α untouched) |
| 501 | `[−7.0e-5, −2.56e-3, −2.67e-3, −2.55e-3]` |
| 550 | `[−0.0797, −0.0913, −0.0895, −0.0864]` |
| 750 | `[−0.3436, −0.3299, −0.3798, −0.3772]` |
| 1000 | `[−0.3726, −0.3066, −0.4467, −0.4382]` |

α `[−0.962, −0.714, −1.439, −1.360]`; normalized radius mean `0.80–0.89`,
max `5.9–7.1`; effective bending angle mean `0.49–0.54` rad, max `3.92–4.17`
(hyperbolic branch, no compression, no overflow). The U-shaped well is gone:
curvature grows monotonically after the cold ramp instead of collapsing to
`~3e-6`.

## Answers

- **H64** (U-shape from the even compression): **SUPPORTED**. `sign_probe`
  reaches **20/20** (`c*=−0.3 → c<−0.15`, `c*=+0.3 → c>+0.15`) and `d(c)` is
  strictly monotone on `[−0.45,+0.45]` including large-radius rows; the exact
  hyperbolic identity is continuous at `u=15` and finite for `‖z‖=100`.
- **H65** (cold-start RNG divergence): **SUPPORTED**. Same-seed construction
  consumes identical RNG draws, `GyroLinear` matches `nn.Linear`'s init and is
  covered by `xavier_init`; the cold stack equals `graphm3` in values,
  gradients and initialized weights.
- **H66** (still loses after the fixes): **SUPPORTED** — `−88` hits versus
  `graphm3`.
- **H62 revisited**: the #513 collapse was caused by the even compression's
  symmetric well; with the monotone distance the same drive grows curvature to
  `−0.44`. The earlier conclusion "the drive prefers zero" does not hold for
  the corrected geometry.
- The representative count improves `#513 → #517` by **+124 hits**
  (`0.091071 → 0.096076`), the best of all curvature variants, and the audit
  loss is the best of the series, but the mechanism remains below the Euclidean
  motif baseline.

## Knowledge increment and decision

Both audited defects were real and both fixes are effective: sign
identifiability is restored and the curvature adapts strongly. Nonetheless,
even with correct, active, monotone hyperbolic curvature shared by the readout
and decoder, the model still loses 88 hits to the Euclidean baseline. Per the
issue's own decision rule ("确认实现完全无误仍无正向增益 → 正式结案第四代读出/解码
Gyro-Linear 路线"), the fourth-generation readout/decoder Gyro-Linear line is
closed; stage two does not start. Any further curvature work must change the
supervision/topology, not the readout distance.

## Verification

Stage4 `PASS` / `archive_ready=true` / `issues=[]`; replay 13/13 PASS from the
generation directory; R2 six-piece `r2:genrec/221/` (52 files). `sign_probe`
20/20; suite 54 passed; mutations A–D caught; four-rank gloo `DDP_OK`.
