# Issue #1087 Stage2 report

| item | value |
|---|---|
| run | `stage2_b5747115b60b41f49881153a3f38edb9` |
| arm | `TIGER_2018_graphm4_v1_l3bias_rq` |
| layout | single card, global batch 4096 (1024 x 4 accumulation) |
| epochs | 1000, exit 0 |
| SID sha256 | `069719ecc3e33c1e3932ff6d7e30c6fc0c78a7c77630141e0ac70489b84be613` |
| checkpoint sha256 | `3459179cf2ac4c3a4ecf029950cfcccc99b79f73118f91ea4a1dd2831d5ffa96` |
| target digest | `b361d940...` |
| gate | 1.0 |
| L1 strength | 0.1 (enabled, 138,154 local / 92,574 long-range edges) |
| L3 bias | enabled, 0.1, context rows 9,754, fingerprint `7818203777b9f89a384277d8` |
| L3 collision | 0.0448498 (raw unique 9,477 / 9,922) |
| export differing items | 0 |
| stage2 metrics | `stage2_metrics/069719...json` |

The ON target digest is `ab3eec65...`; L1/L2 bitwise Phase 1 is true.
