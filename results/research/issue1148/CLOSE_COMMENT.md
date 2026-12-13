## Issue #1148 completed - v60 frozen-L1 residual shape mode (Stage-2 only)

Implemented `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq` from the frozen
baseline, with `model/*.py` 4/4 byte-identical.  The implementation follows the
owner-corrected contract issued on 2026-12-13:

| requirement | result |
|---|---|
| frozen Phase-1 L1 | L1 tokens unchanged after the test optimizer step; frozen params and trainable L1 codebook have `grad is None`; `array_equal` to SID `221404d6...`: **0/9,922 mismatches** |
| residual-only curvature | `r=z-q1`; L2/L3 only; readout sees per-item `r`, never the L1 code |
| per-item target | `Delta_i = beta_C*(I-P0_C)[u_C(i)*r_i]`, rank 32; not a component-constant vector |
| signed weights | `w=exp(clip(F_orth/mean|F_orth|,-3,3))`; degree rho **0.050931** (`<=0.3`) |
| zero flow | constant curvature -> `beta=0`, `Delta=0`; `P0 Delta` error **8.77e-10**; Laplacian row sum **1.71e-13** |
| shape activation | 235 components, 15 non-zero; `beta_zero_fraction=0.93617` (<0.95); 1,580 active items |
| pre-empty gate | `inert=false`; `Delta max=0.831233` (>1e-6) |
| tests | **8 passed** (`tests/pytest_v60.log`); independent dense reference agrees |
| training | none: no Stage2/SID/Stage3/Stage4/R2 |

The future-run gates remain separate and unaudited: L1 movement -> INVALID;
`L2|L1 <= 0.3216` or `full <= 2,136` closes the Stage-2 curvature channel.
The `11,604` L1-hits value remains a future-run expectation.  The same-run
true/permuted component half-split is implemented (`half_split_components`) but
not executed because this issue forbids training.

Evidence: `results/research/issue1148/` (`VERDICT.md`, `REPORT.md`,
`CONTRACT.md`, `offline_precheck`, `MODULE_CHECKS.json`).
Commits: `507b5c2c6d` (out-of-scope #1147 cleanup), `298421c9d2` (v60 base),
and the owner-correction commit (this change).
