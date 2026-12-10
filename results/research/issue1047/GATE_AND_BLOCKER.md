# #1047 CACI gate and accumulation blocker

## CACI effectiveness gate (train_ids, permutation-invariant)
`l1_assignment_change_share` is the fraction of training items whose nearest-L1-center
**distance** changes by more than 1e-6; KMeans label order makes raw index comparison
meaningless (reported separately for transparency).

| motif | change share | index change (label-sensitive) | L1 Chamfer | max displacement | gate |
|---|---:|---:|---:|---:|---|
| m3 | 0.9710 | 0.9882 | 0.00412 | 0.32 | PASS |
| ffl | 0.9821 | 0.9996 | 0.00419 | 0.32 | PASS |
| wedge | 0.9864 | 0.9979 | 0.00543 | 0.36 | PASS |
| m4 | 0.9838 | 0.9920 | 0.00499 | 0.33 | PASS |
| recip | 0.9925 | 0.9938 | 0.00486 | 0.31 | PASS |

All motifs pass the >=5% gate; CACI is not inert at L1 assignment level.

## Blocker after the gate
The five U4 trainers were copied from `graphcoord/<m>_rq` and hardcode
`gradient_accumulation_steps=1`; on one card the effective global batch is **1024**, not
the 4096 required by #1047. No Stage2/SID/Stage3 was started. Per the boundary this needs
a dedicated first-segment fix issue before #1047 can run.
