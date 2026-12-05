## #678 learnable manifold-curvature result — active mechanism, negative

**Official result:** **1,887 / 24,772** hits (`R@10 = 0.0761747134`) vs `baseline_ref = 2,367` → **−480 hits (−1.9377 pp)**; vs `S(m3) = 2,397` → **−510**. The mechanism was active and did not collapse to `c=0`.

### Activation evidence
- `c = c_max·sigmoid(theta)`, `c_max=0.5`, `c_init=0.25`; learned `c_final=0.3756237030`, `R=1.6316368498`, `theta_final=1.1052761078`, `c_grad_last=0.0172168873`.
- All 3 RQ levels `SphericalVQLayer`; `geodesic_assignment_share=1.0`; `z_over_R_max=1.6590`; code radius `1.631637`.
- No graph curvature enters `c`; `kappa_pos=0.4290848290` is diagnostic only.
- SID admission: collision `0.2556944164` (<0.40), occupancy `256/255/250`, quant error `0.643` (warning), effective rank `2.335`.
- `c=0` fallback is the frozen Euclidean layer and is covered by tests.

### Stage2 / Stage3 / Stage4 / R2
- Stage2 `stage2_4a927e198af44f859fa7ab1cdcca9efb`, 4 ranks, 1000 epochs, seed 42.
- Stage3 `Dec-06-2026_01-55-34`, 4 ranks, 150 epochs, seed 42, beam 20.
- Row-level vs baseline_ref: 275 gained, 755 lost, net −480; 1,030/24,772 rows disagree.
- Stage4 `audit_20261205T150432Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/363/`**.
- Tests: **58 passed**.

### Verdict
H2/H4 supported; **H3 refuted**. `c` stayed positive and was actually optimized, so this is not a fallback or self-degeneration. The learnable spherical quantizer is still about 480 hits below the frozen Euclidean m3 baseline, so m3 is **not** passed and ffl must not start. The result is a scientific negative and is archived.
