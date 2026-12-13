## #1160 revision complete

`V61_HYPOTHESIS.md` / `.json` now use a **pure L3 target diffusion operator**:

- `w_e = exp(-eta * |kappa_e|)`, `eta = 1/mean(|kappa_e|)` (0 when mean=0);
- `L(kappa)=I-D^-1/2 W D^-1/2`, `t=1/lambda_max(L(0))`;
- `T_kappa = T0 + (H_t(kappa)-H_t(0)) T0`, fixed Chebyshev/`expm_multiply` `K=64`, tol `1e-10`;
- no `||r_i-e_j||^2 + ...` selection-distance term; native Sinkhorn/cost matrix unchanged; no `model/*.py` change.

Zero flow: `eta=0`, all `kappa=0`, or constant `kappa` => `T_kappa=T0` bitwise, all SID columns reproduce Phase 1.

G1–G4 retained: col1/col2 `0/9,922`, v60g control `col2=7,127`, L1/L2 Jaccard 1.0, per-query dump pre-authorization, `L1 hits < 11,604` falsifier. `source_hashes.txt` and `MODULE_CHECKS.json` updated.

No Stage2/SID/Stage3/Stage4/R2, no rerun, rerank, tuning, or model change.
