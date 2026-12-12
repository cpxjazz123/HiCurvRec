# Issue #1078 report - v33fix recip pilot

## Result

**NEGATIVE_STOP.** Full hits@10 **2,092** / R@10 **0.08445019**;
L1 10,596, L2 3,366, L3 2,630, L3|L2 0.7813.

Full is 20 above v26 but 44 below Phase 1. L1 is 1,694 below v26 and
1,008 below Phase 1; L2 is 869 below v26 and 366 below Phase 1. The issue's
negative condition is met.

## Mechanism path

Stage2 trained the pure-manifold edge kernel `W' = W o K_geo` and used only
`T_on - T_phase1` as the L3 residual target. L1/L2 stayed Phase-1 bitwise.
Stage3 consumed that SID unchanged.

## Evidence

| artifact | value |
|---|---|
| Stage2 run | `stage2_8db7250a2a124f0285c8f9077df7f4c7` |
| SID sha256 | `487bf70628b2c59853f6567493fb6b30da8e32d0207973f493af29ba0770f649` |
| Stage2 collision | `0.04585768998185846` |
| Stage3 run | `Dec-12-2026_11-36-52` |
| test_final sha256 | `ef05a940015f3221fb230349320e5602b19d2330cf616c0496102beb5f27bbc5` |
| trace sha256 | `fcc9114462314c3867abf51e1bfe2cd72d2f93004c4e866d5858540faa747513` |
| rank mismatches | 0 |
| Stage2 frozen during Stage3 | yes (`changed=0`) |

No Stage4/R2/replay/second seed. The negative result closes this recipe.
