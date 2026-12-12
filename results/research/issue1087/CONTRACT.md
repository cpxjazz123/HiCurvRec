# Issue #1087 run contract - m4-v1 pilot

## Fixed inputs

- SID: `results/stage2_RQ-VAE/_runs/stage2_b5747115b60b41f49881153a3f38edb9/TIGER_2018_graphm4_v1_l3bias_rq/result/item_sids.json`
- Stage2 run: `stage2_b5747115b60b41f49881153a3f38edb9`
- checkpoint SHA256: `3459179cf2ac4c3a4ecf029950cfcccc99b79f73118f91ea4a1dd2831d5ffa96`
- SID SHA256: `069719ecc3e33c1e3932ff6d7e30c6fc0c78a7c77630141e0ac70489b84be613`
- locked implementation: `f4fd219a69cc73c603d6a16af4ba581ba43d5982`
- Stage2: 1000 epochs, single card, global 4096, seed 42
- Stage3: 150 epochs, single card, per-rank 1024, seed 42, beam 20, count-only

## Judgment

Phase 1 m4: full 2,021; L1 10,360; L2 3,345; L3|L2 0.7555.

Positive: `full > 2,021`, L1/L2 not below Phase 1, L3|L2 improvement.
Negative: `full <= 2,021` or L1/L2 materially below Phase 1; stop m4 and
diagnose layers.  No Stage4/R2/replay/second seed.

## Evidence

- Stage2 summary must have `gate=1`, L1 strength 0.1, L3 enabled 0.1, context
  fingerprint, export `differing_items`.
- Stage2 `stage2_metrics/<sid_sha>.json` must exist before Stage3.
- Stage3 `test_final.json` must contain `layer_hits`; trace is not required by
  the owner update.
