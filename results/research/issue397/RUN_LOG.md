# Issue #397 - truncated Ollivier-Ricci curvature supervision

- base commit: 0e17b4c1abc8a235f0aa4137e795ae7a81288c8a
- base trainer: 99f3bece6d3c132905a4e297d7742c4669bddfdcd85bb900415a119122cb8009
- candidate trainer: 00a0b2811af7ef2d5667d56b41eaf767254a08d14e917c44784bdb12c848caa4
- curvature target: b25b625be9c917c4ff763f4dda386473172575978c794181c251395dbd40622a
- SID sha256: 46c0c341361b762f311e3490c93278e2daf06c332f18af0e8278a581882da5a4
- Stage2 collision: 0.017033
- Stage3 R@10: 0.0887292104 (R2 170)
- GraphCoord: 0.102939; GraphHyp: 0.102535; Role: 0.091716
- archive note: checks.py infra changed after run (commit 6f72466e), re-certified with --allow-binding-drift

## mechanism diff
Only in stage2_RQ-VAE/TIGER_2018_graphcurv_rq: curvature.py
Only in stage2_RQ-VAE/TIGER_2018_graphcurv_rq/tests: test_curvature.py
Only in stage2_RQ-VAE/TIGER_2018_graphcurv_rq/tests: test_curvature_builder.py
Files stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq/tests/test_trainer_wiring.py and stage2_RQ-VAE/TIGER_2018_graphcurv_rq/tests/test_trainer_wiring.py differ
Files stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq/train_rqvae.py and stage2_RQ-VAE/TIGER_2018_graphcurv_rq/train_rqvae.py differ
