# Issue #1083 run log

| step | command | evidence |
|---|---|---|
| Stage2 start | `stage2_start TIGER_2018_graphrecip_v35_l1gate_l3_rq` | run `stage2_e3f0074cf3d148529f87df8388ce4f9f` |
| graph contract fix | v35 load helper | commit `806fc4310` |
| init-order fix | L1 install after KMeans | commit `8b9f113fe` |
| eval-ids fix | set all ids before get_indices | commit `3f81aa7ab` |
| Stage2 complete | 1000 epochs, exit 0 | collision 0.04747026809111066; gate 1 |
| SID record | `stage2_layers.py` | SID sha `667e5a1f...` |
| Stage3 start | `stage3_start` | pid 738876, gate passed |
| Stage3 complete | 150 epochs | full 2,107 / R@10 0.0850557; rank mismatches 0 |
