# Issue #1085 report - v36 L3 curvature bias

**POSITIVE (weak).** Full **2,142** / R@10 **0.08646859**;
L1 13,141, L2 4,723, L3 3,101, L3|L2 0.6566.

v36 is the first recip candidate to exceed Phase 1 full hits (by 6), and L1/L2
are above v26. The conditional L3|L2 transition is better than v35 (0.6506 ->
0.6566) but still below Phase 1 (0.7471) and below the 0.66 expectation.

| artifact | value |
|---|---|
| Stage2 run | `stage2_5d798668b1d349f2a806971d4d01f13f` |
| SID sha256 | `5ae0e600...` |
| L3 bias | enabled, 0.1, fingerprint `8e110c23...` |
| Stage3 run | `Dec-12-2026_15-33-14` |
| test_final sha256 | `f9a289dac37a4a521f33d723f045c86f3a73f3364195de575afdd7a4b9ef2d12` |
| trace sha256 | `9af3f7a2f494bbe405bc3dcd347e39e63858d00e65f0eb6addecdc0e55e83681` |
| rank mismatches | 0 |
| Stage2 frozen | yes (`changed=0`) |

No Stage4/R2/replay/second seed.
