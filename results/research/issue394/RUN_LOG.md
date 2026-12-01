# Issue #394 - Poincare GraphCoord readout

- base commit: 0e17b4c1abc8a235f0aa4137e795ae7a81288c8a
- base trainer: 99f3bece6d3c132905a4e297d7742c4669bddfdcd85bb900415a119122cb8009
- candidate trainer: 26704766b762d309e1a26ce5ca558d83a7cc3c18c8d15e067f43c44dc56ef5f7
- target: a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef / 3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c
- SID sha256: c605f649fca84d6c8f2013904293464508297c91a07e4c81fc127cb4e202810d
- Stage2 collision: 0.033461
- Stage3 R@10: 0.1025351203 (R2 169)
- GraphCoord R@10: 0.102939
- role2 R@10: 0.091716

## mechanism diff
Files stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq/graphcoord.py and stage2_RQ-VAE/TIGER_2018_graphhyp_rq/graphcoord.py differ
Only in stage2_RQ-VAE/TIGER_2018_graphhyp_rq/tests: test_hyperbolic.py
Files stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq/train_rqvae.py and stage2_RQ-VAE/TIGER_2018_graphhyp_rq/train_rqvae.py differ
