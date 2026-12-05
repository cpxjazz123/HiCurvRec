# Issue #663 run log

- INFRA_MODE=FROZEN.
- Candidate `stage2_RQ-VAE/TIGER_2018_graphm4_overlapdamp_v2_rq`; framework from `graphcoord/TIGER_2018_graphm4_rq`, mechanism diff v2.
- Target `cad0aa9dd7538f86eff55a871b7f53f535bf8ab64d63872fec18bf8b3864f64d`.
- beta=0 target arrays equal `graphm4.build_arrays`.
- 50 tests pass; grad_check PASS; 4-rank DDP PASS.

## Stage2 (stage2_a11de57175f94d33bc3e3bb55e5cd13b)
- 1000 epochs, 4 ranks, final collision `0.0328563`, SID `c727709a…`.
- Stage3 started `19:16:03`, generation `Dec-05-2026_19-19-28`.
