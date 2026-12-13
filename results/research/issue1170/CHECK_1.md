# Issue #1170 check

| item | result |
|---|---|
| Stage2 run | `stage2_3727f119348042f7bfb443bf51dbb9a2` |
| Stage2 epochs | `1000` |
| global batch | `4096` (`1024×4`) |
| final SID SHA | `1aed23ed9ba0...` |
| G1 | `col1=0`, `col2=0`, pass |
| anchor audit | `4281` anchors, `0` mismatches |
| four-code uniqueness | `9922/9922` |
| G2 L1/L2/L3 token Jaccard | `1.0/1.0/1.0` |
| G2 L3 triple Jaccard | `0.2945774304` |
| L3 collision | `0.0855674259` |
| Stage3 | 150 epochs, single card, COUNT_ONLY |
| Stage3 checkpoint SHA | `1da4ed4bb15b...` |
| L1 / L2 / L3 / full | `10364 / 3134 / 2391 / 1897` |
| L1 delta / full delta | `-1240 / -239` |
| R@10 | `0.0765783950` |
| classification | `NEGATIVE_VALID / V62_PREFIX_LEAK` |
| Stage4 / R2 / rerank | none |
