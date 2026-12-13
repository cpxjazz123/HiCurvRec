# Issue #1164 check log

| check | evidence | result |
|---|---|---|
| Stage2 completion | run `stage2_3a6b5a07bf5543f583b08d8ab3032dce` | 1000/1000 epochs, exit 0 |
| G1 | `STAGE2_MANIFEST.json` / `g1_check.py` | col1=0, col2=0 |
| G2 | `STAGE2.json` | L1=1.0, L2=1.0, L3 triple=0.0061887571 |
| Stage2 collision | `STAGE2.json` | L3=0.1854464826; L4=0 |
| Stage3 completion | `test_final.json` | 150/150 epochs |
| Stage3 score | `test_final.json` | full=1,636; R@10=0.0660423058 |
| Falsifier | issue rule | L1=9,411 < 11,604 -> `V61_PREFIX_LEAK` |
| Boundary | logs | no Stage4/R2/rerank/replay/multi-seed/tuning |
