# Issue #1161 check 1

| check | result |
|---|---|
| tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq` |
| `model/*.py` 4/4 | byte-identical to Phase-1 baseline |
| items / valid | 9,922 / 2,052 |
| T0 SHA-256 | `bc09e02f8185bbb7896bc39a3457c9669339d759ca4dd75a54e31961e6d08d97` |
| T_kappa SHA-256 | `2e78078b7efb1ce1fdbaf939d4c0b5c70db1d5a4bb98cef12815d67ff7c6ba9a` |
| target digest | `bbb04f2db9fcfa28393ae4d8bb5bc3a1fd082fd03d86537874a4da77a4370be8` |
| eta | 0.7120894225 |
| degree Pearson | 0.0519684904 <= 0.3 |
| degree Spearman | 0.0512591990 <= 0.3 |
| relative target norm | 0.0814805892 |
| moved fraction | 0.1592420883 |
| lambda_max / lambda_second_largest / true λ2 | 2.0 / 2.0 / 0.0
| components / largest | 235 / 1,456 |
| zero-flow tests | eta=0 / all-zero / constant -> `array_equal(T_kappa,T0)` |
| full SID zero-flow | 3-column SID reproduces Phase 1 |
| Chebyshev | 1,456-node reciprocal component vs `expm` <= 1e-10 |
| candidate tests | 80 passed |
| Stage2 identity tests | 14 passed |
| G1 v60g control | col1=0, col2=7127, pass=false |
| training | none |
