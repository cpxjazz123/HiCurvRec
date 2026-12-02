# Issue #505 verdict — curvature-adaptive motif diffusion (`graphm3_curv`)

## Final numbers (single frozen run, 24,772 test rows)

| metric | value |
|---|---|
| Stage2 run | `stage2_9393759b3ab94f109c3048bbdd0296e2` (4 ranks, 1024/rank, global 4096, 1000 epochs, seed 42) |
| SID sha256 | `901bd5b9df23172525d24920b1c672176b82384d0c92dde159b1db1de9f9e043` |
| collision / occupancy | `0.086676` / `222·256·256` |
| SID gate | `allow=true` (quant `0.0616`, rank `4.09`, no warnings) |
| Stage3 generation | `Dec-03-2026_00-23-36`, 150/150 epochs, beam 20, seed 42 |
| Stage4 | `PASS`, `archive_ready=true`, `issues=[]` |
| replay | 13/13 PASS |
| R2 | `r2:genrec/212/` (52 files) |
| `test_R@5` / `test_R@10` | `0.073187` / `0.090304` (2,237 hits) |

## Paired differences on the same rows

| reference | R@10 | hit difference | pp difference |
|---|---:|---:|---:|
| `base_rq` | 0.084491 | **+144** | **+0.581** |
| `graphm3` (Euclidean triangle) | 0.099629 | **−231** | **−0.933** |
| `graphwedge` | 0.098942 | −214 | −0.864 |
| `graphm3w` | 0.097974 | −190 | −0.767 |
| `graphm4` | 0.093089 | −69 | −0.279 |
| `graphm34` | 0.093896 | −89 | −0.359 |
| `graphffl` | 0.093008 | −67 | −0.271 |
| `graphrecip` | 0.086065 | +105 | +0.424 |
| R2 163 | 0.102939 | −313 | −1.264 |
| R2 123 | 0.103585 | −329 | −1.328 |

First failure `L1/L2/L3/full` = `12,036 / 8,286 / 1,342 / 871`; conditional
`L2|L1 = 0.3494`, `L3|L2 = 0.6984`, `full|L3 = 0.2802`; `l1_hard_er = 12.101`
(`p_pos = 0.09599`, `p_neg = 0.007933`); zero-hit share
`L1 0.4859 / L2 0.8204 / L3 0.8745 / full 0.9097`.

## Curvature trajectory (mechanism intermediates)

| quantity | start | end |
|---|---|---|
| `c₁,c₂,c₃` | `[4.3e-6, 5.0e-6, 5.4e-6]` | `[0.23430, 0.21045, 0.17127]` |
| sectional `4c` | ≈0 | `[0.9372, 0.8418, 0.6851]` |
| `c_g` | 0 | `−1.29e-05` |
| `ρ₁,ρ₂,ρ₃` | `[1,1,1]` | `[0.9911, 0.9993, 0.9997]` |
| `ρ_g` | — | `1.00013` |

SID catalogue: distinct L2 `5,356`, distinct L3 `9,062`, L3 refinement gain
`1.1423` bits, prefix entropy `7.305 / 11.915 / 13.057`. Fit audit
`audit_loss = 0.045532`, `audit_swap_delta = 6.41e-05`, target coverage
`0.79137`.

## Hypothesis outcome

| id | statement | status | evidence |
|---|---|---|---|
| H42 | Curvature-adaptive quantization beats Euclidean `graphm3` | **REFUTED** | 2,237 vs 2,468 hits (−0.93 pp) |
| H43 | The task is Euclidean-optimal: curvature stays ~0 and the score is unchanged | **REFUTED** | quantization curvature moved to +0.23/+0.21/+0.17 |
| H44 | Curvature drifts strongly and mis-adaptation hurts | **SUPPORTED** | strong positive drift; below every Euclidean motif except reciprocal |

## Knowledge increment

The learnable-curvature mechanism is not inert: under the scale-corrected VQ loss
the three quantization levels travel from Euclidean to strong positive curvature
(sectional ≈0.94/0.84/0.69) while the readout curvature stays at zero. That
movement lowers the quantization objective but produces a worse SID layout: the
candidate falls below every Euclidean motif variant (`graphm3`, `graphwedge`,
`graphm3w`, `graphm4`, `graphm34`, `graphffl`) and only beats `graphrecip` and
`base_rq`. The motif-coordinate readout has no curvature preference (`c_g≈0`),
so the drift is driven by the quantization geometry, not by the triangle target.
Curvature on the VQ side is therefore harmful at this scale; any future attempt
must either constrain the curvature range, decouple the readout loss from the
VQ geometry, or explain why the VQ objective and the SID quality disagree.
