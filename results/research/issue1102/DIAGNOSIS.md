# Issue #1102 diagnosis - v40 L1 capacity pilot

## Trigger

#1101 fixed the 512-capacity guard wiring.  #1102 authorizes one recip v40
single-card Stage2/Stage3 run.

## Hypothesis

| id | statement | status before run |
|---|---|---|
| H19 | L1 512 reduces L1 collision below 0.9747 and raises L1 hits above 11,604. | UNTESTED |
| H20 | Larger L1 capacity improves full above 2,136. | UNTESTED |
| H21 | Capacity alone does not solve full; L2/L3 remains the bottleneck. | UNTESTED |

## Six questions

1. **Problem:** L1 codebook is nearly saturated at 251/256; v39 L1 collapse.
2. **Evidence:** Phase1 L1 unique 251/256, max bucket 144-158; v39 L1 -1,114.
3. **Mechanism:** only L1 capacity 256→512; target/model unchanged.
4. **Difference:** structural capacity reallocation, not edge weights or parameters.
5. **Metric:** L1 hits >11,604, L1 collision <0.9747; full >2,136.
6. **Knowledge if negative:** stop L1 capacity direction; no 512/1024/2048 scan.

No Stage4/R2/replay/multi-seed.
