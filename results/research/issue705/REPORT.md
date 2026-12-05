# Issue #705 report — magnetic Laplacian complex-phase embedding

## Candidate

- Tree: `stage2_RQ-VAE/TIGER_2018_graphffl_maglap_rq`
- Mechanism: `model/maglap.py`
  - `P = D_out^-1 B`, `S = (P - P^T)/4`
  - `theta_ij = 2*pi*q*S_ij`, `q=1`
  - `H = A * exp(i*theta)`, `A = 1[B + B^T > 0]`
  - `L = diag(A1) - H`; 16 smallest-magnitude complex eigenvectors
  - coordinates = real/imag parts, standardised, clipped to [-5,5]
  - fixed `MAGLAP_ALPHA=1.0` (replaces the FFL target; no learned gate/tuning)
- Tests: 44/44 pass (`tests/test_maglap.py` 6 + gradient and wiring).

## Runs

| run | purpose | result |
|---|---|---|
| `stage2_e5461d7c8b3749d18e5a345e0e911727` | first Stage2 | rejected: unclipped target caused graph loss 1e18 |
| `stage2_af9c6aa0e28141aaa5564aab8c8744cb` | second Stage2 | rejected: DDP broadcast bug left ranks 1–3 with garbage targets |
| `stage2_e03b2c337d834325a09b64f1a9012310` | official Stage2 | 1000/1000 epochs; stable graph loss; SID `b04702e1…` |
| `Dec-06-2026_10-04-27` | official Stage3 | 150/150, beam 20, **2,166 / 24,772** |

Stage2 SID metrics (recorded before Stage3):

- L3 collision **0.0342673**
- `l1_hard_er` **8.63818**
- distinct L2 prefixes 6,405; distinct trigrams 9,582
- SID quality: quant error 0.0608, effective rank 1.553 (diagnostic only)

Official Stage2 diagnostics: `maglap_alpha=1.0`, `maglap_flux_q=1`,
`maglap_delta_norm=514.39`; graph loss max 3.1e-4 at final weight.

## Result

| metric | value |
|---|---:|
| Stage3 hits | **2,166** |
| R@10 | 0.0874374294 |
| `baseline_ref(ffl)` | 2,324 |
| `S(ffl)` | 2,354 |
| delta vs S | **−188** |
| paired vs #700 R3 (2,324) | −158; gained 344, lost 502 |

Stage4 `audit_20261205T231416Z`: PASS, `archive_ready=true`, no issues.
R2: **`r2:genrec/372/`** (49 files, six-piece layout).

## Conclusion

The magnetic Laplacian phase target is implemented and active, but it does not
improve the ffl family: 2,166 is 188 below the calibrated gate and 158 below the
best rerun baseline. H1 is refuted; H0 supported. The next ffl mechanism should
not reuse this localised eigenvector construction without a different spectral
selection or normalisation argument.
