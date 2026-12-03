# Issue #595 verdict — CurvHierCodeRQ

## Outcome

| gate | hits | Recall@10 | line | delta | result | Stage4 | R2 |
|---|---:|---:|---:|---:|---|---|---|
| A graphwedge | **2,545** | `0.10273696108509607` | 2,481 | **+64** | **PASS** | PASS | `r2:genrec/292/` |
| B graphm3 | **2,288** | `0.09236234458259325` | 2,468 | **−180** | **FAIL** | PASS | `r2:genrec/293/` |

A is **+8** vs `#593`, **+41** vs `#591`, **+33** vs `#589`, but **−65** vs `#579`.
B is **−57** vs `#593`, **−69** vs `#591`, **−78** vs `#579`, **−108** vs `#589`.
The mechanism trades L1 for L2: A L1 first-failure 12,143 and L2 8,202; B L1 11,494
(best in the series) but L2 9,131 and `L2|L1 = 0.3123`.

## Code evidence

- `curvhiercode.py` prefix loss and curvature weights are exercised by the 3×3 diagonal
  gradient test: each band touches exactly one codebook; encoder/head gradients are zero.
- `kappa=0` gives exact zero codebook loss; `return_code_vectors=False` is bit-identical to
  the frozen forward; empty valid masks return 0.
- `#579` target identity retained: `kernel_sph_max 1.2671` (wedge) / `1.0941` (m3),
  `diagonal_max_abs 0`.
- Four-rank gloo smokes: `DDP_OK world=4`, all four ranks bitwise equal for all three
  `embed.weight` and the head parameters.
- A audit: `kappa=0.660948`, `r_plus=0.858158`, weights `0.23546/0.42872/0.33582`,
  `audit_cb_l1_8=0.131697`, `audit_cb_l2_16=0.169065`, `audit_cb_l3_32=0.228953`.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_2c4dd2edebaa4fcd9b26e94cb1d4a070` |
| collision | `0.03628300745817381` |
| first failure L1/L2/L3/full | `12,143 / 8,202 / 1,163 / 719` |
| conditional L2\|L1 / L3\|L2 | `0.35054 / 0.73729` |
| paired vs #593: hits / pp / swaps | `+8 / +0.0323 / 455/447` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_755ecb8732024685a25c39105fcca9e9` |
| collision | `0.06843378351138885` |
| first failure L1/L2/L3/full | `11,494 / 9,131 / 1,085 / 774` |
| conditional L2\|L1 / L3\|L2 | `0.31232 / 0.73837` |
| paired vs #593: hits / pp / swaps | `−57 / −0.2301 / 414/471` |

## Hypotheses

| id | status | result |
|---|---|---|
| H1 hierarchical direct codebook gradient improves L2/L3 | **REFUTED** | B L2 first-failure rises to 9,131 and `L2|L1` drops to 0.3123; A only +8 over `#593`. |
| H2 frozen assignment/decoder remains binding | **SUPPORTED** | B is 180 below `#488`; the codebook-aligned branch cannot buy back the score. |
| H3 detached prefixes give strict diagonal gradients | **SUPPORTED** | 3×3 white-box test passes: only the intended codebook receives gradient. |

## Knowledge increment
Direct codebook geometry is implemented correctly and changes the error profile (B L1 first-failure
is the best in the series), but it over-concentrates L2 and does not improve the composite score.
The remaining problem is the L1→L2 allocation/decoder, not the absence of a codebook gradient.

## Closing checks
1. Production code implemented: yes (two v2 trees with optional read-only forward).
2. Tests executed: yes (49+56 passed, 1 skipped; two DDP smokes).
3. Training completed: yes (two Stage2, two Stage3, Stage4 PASS, R2 archives).
4. Infra boundary: FROZEN; baseline, `tools/`, `assets/`, assignment/STE/quant_loss untouched.
5. Executable work remaining: no.

Evidence: `DIAGNOSIS.md`, `HYPOTHESES.json`, `RUN_LOG.md`, `PROVENANCE.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `stage4_audit_a.json`, `stage4_audit_b.json`.
