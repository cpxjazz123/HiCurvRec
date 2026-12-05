# Issue #685 run log — BiSpectralProductCurvRQ

## C1. Mechanism

- Start `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq`; VQ and graphffl frozen.
- Deterministic `R_out` (top-16 right) and `R_in` (top-16 left) of `D^-1W`.
- Product manifold `exp_{c_out}(R_out) ⊕ exp_{c_in}(R_in)`; zero-init alpha gate.

## C2. Stage2

- Run `stage2_2e72be5bf45249cc8195e48c1fb1cdd7`; 4 ranks, 1000 epochs, seed 42.
- `alpha=0.5907536546`, `c_out=0.0245931782`, `c_in=-0.0013964197`;
  gradients nonzero; alpha0 target equals T0.
- SID collision `0.0862729288`, occupancy `227/255/256`, quant error
  `0.0526`, effective rank `6.223`; `l1_hard_er=11.3157`.

## C3. Stage3

- Generation `Dec-06-2026_03-44-53`; 4 ranks, 150 epochs, seed 42, beam 20.
- **2,264 / 24,772**, `R@10=0.0913935088`.
- Deltas: baseline 2,304 (-40, -0.1615 pp); S(ffl) 2,334 (-70); #683 2,321
  (-57); base_rq 2,093 (+171); R2 163 2,550 (-286); R2 123 2,566 (-302).
- Row swaps: 432 gained, 472 lost, 904/24,772 disagree.
- Decode trace and table present; Stage4 reproduced the archived numbers.

## C4. Tests / Stage4 / R2

- 43 tests passed; 5/5 mutations detected.
- Stage4 `audit_20261205T165414Z`: PASS, archive_ready=true, issues=[].
- R2: **`r2:genrec/367/`**.
