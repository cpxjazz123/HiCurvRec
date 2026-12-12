# Issue #1130 report - v54 combined Laplacian heat target (first stage)

**PASS** for the target-only first stage.

- Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v54_combheat_rq`.
- Operator: `L_C=D_C-A_C`; `H_t=exp(-tL_C)`; `t=exp(-mean|kappa|)`.
- Target: `Z'=(1-beta)Z+beta H_t Z`; `beta=mean|kappa_C|/(1+mean|kappa_C|)`.
- Zero mode: `1/sqrt(n)`, `P0=11^T/n`.
- Target: `(9,922,32)`, valid 2,052, rank 32, 235 components.
- beta: `0` to `1/3`, mean `0.00907398`, 223 zero components.
- `P0` error `1.78e-14`; target SHA `b781a743...`; digest `fd618d43...`.
- Full tree tests: `73 passed`.
- No Stage2/SID/Stage3/Stage4/R2/replay/training/tuning.
