# Issue #1161 check 1

| check | result |
|---|---|
| tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq` |
| `model/*.py` 4/4 | byte-identical to Phase-1 baseline |
| target items/valid | 9,922 / 2,052 |
| T0 SHA-256 | `2d6de484fbd3486d77767bb1cde9bf18568cea558847ba347bbe3abf62684de3` |
| T_kappa SHA-256 | `755f0d764c823296c25236f7ba56b3f514606f8806d6fc3f043476a66830d9ae` |
| target digest | `b175b7ac6000a4d0e1dcd4ebaf83af9ab6bb5a041f8272e5d20f3f1e838979c6` |
| eta | 0.2946491383 |
| degree rho | 0.2637094050 <= 0.3 |
| t | 0.6590048539 |
| zero-flow tests | eta=0 / all-zero / constant -> `array_equal(T_kappa,T0)` |
| Chebyshev | 1,456-node cycle vs `expm` <= 1e-10 |
| test suite | 74 passed |
| G1 v60g control | col1=0, col2=7127, pass=false |
| training | none |
