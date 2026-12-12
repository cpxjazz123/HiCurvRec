# Issue #1083 report - v35 gated v26 L1 + L3

**NEGATIVE_STOP.** Full **2,107** / R@10 **0.08505571**;
L1 12,200, L2 4,345, L3 2,827, L3|L2 0.6506.

The gate worked as designed: Stage2 recorded `gate=1.0`, v26 L1 enabled at
strength 0.1, and L3 residual active. L1/L2 were restored to near-v26 levels,
but full remained 29 below Phase 1 and L3|L2 fell from 0.7471 to 0.6506.
Per #1082's pre-registered escalation, the combination family is stopped.

| artifact | value |
|---|---|
| Stage2 run | `stage2_e3f0074cf3d148529f87df8388ce4f9f` |
| SID sha256 | `667e5a1f...` |
| L1 fingerprint | `fdacc0e59ca18392be659907` |
| Stage3 run | `Dec-12-2026_14-17-16` |
| test_final sha256 | `dc7417549c7f4a3eb6bbc464bbbe7f1293127b16534df1c5feb8db07f36d22e9` |
| trace sha256 | `9a61a422325601fa9786effb4ab18707c2286b05891c85abda1b2b70902602ef` |
| rank mismatches | 0 |
| Stage2 frozen | yes (`changed=0`) |

No Stage4/R2/replay/second seed; no successor arm.
