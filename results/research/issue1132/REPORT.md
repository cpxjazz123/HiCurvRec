
> **DEFECT NOTE (2026-12-13, issue #1137):** the curvature used here is the custom
> `F = 2 - #triangles`; it is **not** standard augmented Forman-Ricci
> (`F = 4 - d_i - d_j + 3T`). The v55/v56 results are evidence only for the
> custom `2-T` curvature and must not be cited as Forman-Ricci evidence.
# Issue #1132 report - v55 Forman heat target (first stage)

**PASS** for the target-only first stage.

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v55_formanheat_rq`.
- Curvature: augmented unit-weight Forman `F=2-#triangles`; dyads `F=2`,
  triangle edges `F=1`, 4-cycle edges `F=2`, K4 edges `F=0`.
- Operator/target: `L=D-A`; `H_t=exp(-tL)`; `Z'=(1-beta)Z+beta H_t Z`.
- Target `(9,922,32)`, valid 2,052, rank 32, 235 components.
- beta `[0.5,0.7913]`, mean `0.6644`, no zero-beta components.
- `P0` error `1.07e-14`; target SHA `8924f599...`; digest `4f28a731...`.
- Full tree tests: `74 passed`; v54 doc cleanup: `73 passed`.
- No Stage2/SID/Stage3/Stage4/R2/replay/training/tuning.
