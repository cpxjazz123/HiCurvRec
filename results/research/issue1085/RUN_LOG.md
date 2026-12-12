# Issue #1085 run log

| step | command | evidence |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphrecip_v36_l3bias_rq` | run `stage2_5d798668b1d349f2a806971d4d01f13f` |
| graph-contract fix | v36 context helper | commit `5c7341ef2` |
| Stage2 complete | 1000 epochs, exit 0 | SID collision 0.0478734; gate 1 |
| SID record | `stage2_layers.py` | SID sha `5ae0e600...` |
| Stage3 start | `stage3_start` | pid 1005553, gate passed |
| Stage3 complete | 150 epochs | full 2,142 / R@10 0.0864686; rank mismatches 0 |
| trace merge | full-trace pre-change path | decode_trace.npz written |
**Decision:** POSITIVE (weak).
