
> **DEFECT NOTE (2026-12-13, issue #1137):** the curvature used here is the custom
> `F = 2 - #triangles`; it is **not** standard augmented Forman-Ricci
> (`F = 4 - d_i - d_j + 3T`). The v55/v56 results are evidence only for the
> custom `2-T` curvature and must not be cited as Forman-Ricci evidence.
# Issue #1134 report - v56 dimensionless Forman heat (first stage)

**PASS** for the target-only first stage.

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v56_formannorm_rq`.
- Curvature: raw `F=2-#triangles`; fixed scale `s=mean|F|=3.5939072107`;
  `Fhat=F/s`; `mean|Fhat|=1`.
- Operator/target: `L=D-A`; `t=e^-1`; `H_t=exp(-tL)`;
  `Z'=(1-beta)Z+beta H_t Z`; `P0=11^T/n`.
- Target `(9,922,32)`, valid 2,052, rank 32, 235 components.
- beta `[0.21767963,0.51330762]`, mean `0.35576699`, no zero-beta components.
- `P0` error `1.15e-14`; target SHA `135f99cc...`; digest `da66ce92...`.
- Full tree tests: `74 passed`.
- No Stage2/SID/Stage3/Stage4/R2/replay/training/tuning.
