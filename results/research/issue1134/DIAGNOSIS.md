# Issue #1134 diagnosis

## Prior failure (#1133, v55)

| metric | Phase 1 | v55 | v54 | v52 |
|---|---:|---:|---:|---:|
| full | 2,136 | 1,769 | 2,013 | 1,957 |
| L1 | 11,604 | 10,342 | 10,605 | 10,024 |
| L2 | 3,732 | 2,890 | 3,286 | 2,889 |
| L3 | 2,788 | 2,247 | 2,588 | 2,464 |
| L2\|L1 | 0.3216 | 0.2794 | 0.3099 | 0.2882 |
| L3\|L2 | 0.7471 | 0.7775 | 0.7876 | 0.8529 |

Stage2 collision `0.0422294`; occupancy L1 `253/193`, L2 `255/245`, L3 `256/105`.
v55's raw Forman mean `|F|=3.594` produced `t=0.02749`, too close to identity.
v56 normalizes by that fixed statistic, giving `t=e^-1`; it keeps the v54/v55
combinatorial Laplacian, uniform zero mode, and single target.

## This stage

Implementation-only checks: small-graph F/Fhat, `mean|Fhat|=1`, `t=e^-1`,
beta range, P0, `P0 Z'=P0 Z`, `beta=0`, zero-Forman gate, target SHA,
model/codebook boundaries. No training or SID/Stage3 was run.
