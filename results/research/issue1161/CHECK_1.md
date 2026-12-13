# Issue #1161 check log

| check | command/evidence | result |
|---|---|---|
| candidate suite | `python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq/tests -q` | 76 passed |
| target build | `scripts/build_target_v61.py` | `target_identity.json` written |
| target load | `V61Target` | content digest/T0/Tk identity verified |
| heat accuracy | 1,456-node largest reciprocal component vs `scipy.linalg.expm` | `<=1e-10` |
| zero flow | eta=0, all kappa=0, all kappa=constant | `array_equal` |
| G1 | v61 export + `issue1158/g1_check.py` | col1=0, col2=0 |
| model boundary | byte comparison to baseline | 4/4 identical |
| training | none | no Stage2/SID/Stage3/Stage4/R2 |
