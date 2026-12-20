# Round 147 Diagnosis — angular isotropy + decoupled bounded radius

## Evidence from round 146
- Observed Stage3 R@10 ordering: `A > B > D > C` (`0.0996286 > 0.0898595 > 0.0879622 > 0.0875989`); neither required D-first ordering held.
- Decoupled radial scalar reduced C/D relation loss strongly (`C 1.2741->0.6932`, `D 1.2800->0.6013`) but angular diversity collapsed (Stage4 effrank `4.62/5.10/2.86`, mean cos `0.285/0.757/0.789`), and Stage3 dropped below fixed A. Round-143 isotropic regularization had preserved high effrank and produced B/C above A, but coupled radial freedom was absent.

## Round 147 hypothesis and six checks
1. Is the change isolated to MotifGraphSID? Yes: only target geometry/readout changes; Stage2/Stage3 training configurations and candidate trees preserve v3 otherwise.
2. Are the fixed group definitions preserved? Yes: A fixed reused; B hyperbolic ranking only; C Euclidean ranking + train-only multigranularity relation; D hyperbolic ranking + train-only relation; fresh r147_B/C/D trees bind frozen targets.
3. Are model/quantizer/training configs unchanged? Yes: 4 GPU, 1000 epochs, seed 42, batch 4096/rank/global 16384; Stage3 150 epochs, beam 20, deterministic.
4. Are labels leakage-free? Yes: relation pools read only from `results/research/rq2_multigranularity_geometry/relation_supervision_pools.npz`, source split train; valid/test hierarchies are evaluation only.
5. Is the mechanism mathematically defined? Yes: v3 unit directions `U` receive isotropic penalty `D*||U^T U/N - I/D||_F^2` at fixed weight 1.0; separate per-item positive bounded radial scalar `r_i = 4*sigmoid(s_i)` initialized at `r_i=1` (`s_i=log(1/3)`) forms `z_i = r_i*u_i`; invalid rows zeroed; C/D keep train-only scale-free log-ratio relation supervision; B/D export tangent targets to RQ-VAE.
6. What falsifies the hypothesis? Angular collapse or failure of B–D to satisfy `D > C > B > A` / `D > B > C > A` under complete formal Stage2/Stage3.

## Target-training observation (recorded before formal Stage2)
- B: effective rank `31.340`, mean cosine `0.00349`, norms `0.115 / 1.782 / 3.923`, target test top10 `0.06739`.
- C: effective rank `31.375`, mean cosine `0.03837`, norms `0.202 / 2.269 / 3.798`, relation loss `1.2898 -> 1.2197`, target test top10 `0.06646`.
- D: effective rank `30.228`, mean cosine `0.00449`, norms `0.022 / 1.692 / 3.744`, relation loss `1.2955 -> 0.9561`, target test top10 `0.07225`.
- Angular isotropy prevented collapse and radial diversity remained nonzero; D has the strongest target test top10 among B–D. Formal B–D Stage2/Stage3 will complete and be reported.
