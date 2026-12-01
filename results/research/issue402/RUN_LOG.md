# Issue #402 - curvature-reweighted GraphCoord supervision

- base commit: 0e17b4c1abc8a235f0aa4137e795ae7a81288c8a
- base trainer: 99f3bece6d3c132905a4e297d7742c4669bddfdcd85bb900415a119122cb8009
- candidate trainer: ad08385501f14f75972cf6ca1c7f27c78e70d52a964b7ebebac9077a84977fca
- curvature target: b25b625be9c917c4ff763f4dda386473172575978c794181c251395dbd40622a
- weight stats: min 0.8013, max 1.2019, mean 1.0, missing 0, normalizer 0.998399
- SID sha256: 7cd588b4fb1ef0d51da1c43274494c91e5f2c98bebb5d3c29adfe4304fe8a654
- Stage2 collision: 0.035981
- Stage3 R@10: 0.0994671403 (R2 171)
- GraphCoord 0.102939; curvature head 0.088729

## mechanism diff
Only in stage2_RQ-VAE/TIGER_2018_graphrew_rq: curvature.py
Files stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq/graphcoord.py and stage2_RQ-VAE/TIGER_2018_graphrew_rq/graphcoord.py differ
Only in stage2_RQ-VAE/TIGER_2018_graphrew_rq/tests: test_row_weights.py
Files stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq/train_rqvae.py and stage2_RQ-VAE/TIGER_2018_graphrew_rq/train_rqvae.py differ
