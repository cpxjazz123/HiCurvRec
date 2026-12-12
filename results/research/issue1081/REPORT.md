# Issue #1081 report - v34 delayed L3

**NEGATIVE_STOP.** Full hits@10 **1,665** / R@10 **0.06721298**;
L1 9,339, L2 2,688, L3 2,138, L3|L2 0.7954.

The Phase A/B schedule was verified in-training: `l3_target_loss=0.0` before epoch
500 and active afterwards. It did not preserve L1/L2; final full is 471 below
Phase 1 and 407 below v26. Per #1080's pre-registered escalation, the L3 residual
family is stopped.

| artifact | value |
|---|---|
| Stage2 run | `stage2_037054dbc32543f59411119197766942` |
| SID sha256 | `3839f4947d59c20f2c54928725b1d5a224947dd48c3948597a2d9e99daeb0d3e` |
| Stage3 run | `Dec-12-2026_12-46-36` |
| test_final sha256 | `f64b1ea33a818958eae0c7a207ae9a4b90523aaae15f995d4456fe5b9e309208` |
| trace sha256 | `cd4ac31fe2e1525813efffac56bce81b0421b63057915608d93c8a2966a0e13a` |
| rank mismatches | 0 |
| Stage2 frozen | yes (`changed=0`) |

No Stage4/R2/replay/second seed. No successor arm.
