# Issue #1156 run log

1. Host check: 18/18 hashes, frozen Delta `f1ea`, Phase-1 SID `221404`, graph `775f`, model 4/4.
2. Stage2 `stage2_82847f81a9c145faa3cc8d207694c74d`: 1000/1000 epochs, 203.70 s, final collision 0.075186, last collapse 0.962086.
3. Export: SID `4df7bdb1...`, L1 mismatches 0, `stage2_changed=0`.
4. Layer record: `results/stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/stage2_metrics/4df7bdb1...json`.
5. Stage3 `Dec-13-2026_23-50-48`: 150/150 epochs, 2574.3 s training, COUNT_ONLY; test written.
6. Gate: `INVALID_PREFIX_COUNT_FREEZE` (L1 10,410 != 11,604); full 1,857 <= 2,136. No second run.
