# Issue #683 run log — DirectedCurvCorrectionRQ

## C1. Baseline and mechanism

- Start: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphffl_directedcurv_rq`.
- `model/layers.py` and `graphffl.py` copied unchanged from the baseline.
- Directed embedding: row-normalised forward FFL `D^-1 W`, top-32 right
  singular vectors, deterministic sign; no graph curvature.
- `T = T0 + alpha·(exp_0^c(R) - T0)`, `alpha=clamp(theta_alpha,0,1)`,
  `c=0.5·tanh(theta_c)`.

## C2. Stage2

- Run `stage2_8f3c04fb093b4a44b32d3067f80695d3`; 4 ranks, 1000 epochs, seed 42.
- `alpha_final=0.5908373992`, `c_final=0.0946860040`,
  `alpha_grad=0.0019311378`, `c_grad=7.9716e-08`; alpha left zero and c moved.
- `alpha0_target_equal=True`; final target delta norm nonzero.
- SID: collision `0.0889941544`, occupancy `237/256/256`, quant error
  `0.0529`, effective rank `6.610`; `l1_hard_er=11.0393`.
- Layer record:
  `results/stage2_RQ-VAE/TIGER_2018_graphffl_directedcurv_rq/stage2_metrics/e1f6719b90ff4d6c6b96395614f6f1d80448187f2e752209b60e1d5fbae5f397.json`.

## C3. Stage3

- Generation `Dec-06-2026_03-18-51`; 4 ranks, 150 epochs, seed 42, beam 20.
- **2,321 / 24,772**, `R@10=0.0936944938`.
- Deltas: baseline_ref 2,304 (+17, +0.0686 pp); S(ffl) 2,334 (-13,
  -0.0525 pp); base_rq 2,093 (+228); R2 163 2,550 (-229); R2 123 2,566 (-245).
- Row swaps: 446 gained, 429 lost, 875/24,772 disagree.
- Decode trace and trace table present; Stage4 reproduced the archived numbers.

## C4. Tests / Stage4 / R2

- `43` tests passed (including 7 directed); `5/5` mutations detected.
- Stage4 `audit_20261205T162817Z`: PASS, archive_ready=true, issues=[].
- R2: **`r2:genrec/366/`**.
