# Issue #1098 report - recip v39 node-potential pilot

## Result: NEGATIVE, permanently stop edge-weight family

| metric | Phase 1 | v36 | v38 | v39 | Δ vs Phase 1 |
|---|---:|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,142 | 2,096 | **1,888** | **-248** |
| R@10 | 0.0862264 | 0.0864686 | 0.0846117 | 0.0762151 | -0.0100113 |
| L1 | 11,604 | 13,141 | 11,408 | 10,490 | **-1,114** |
| L2 | 3,732 | 4,723 | 3,623 | 2,937 | -795 |
| L3 | 2,788 | 3,101 | 2,685 | 2,379 | -409 |
| L3\|L2 | 0.74705 | 0.65657 | 0.74110 | 0.81001 | +0.06296 |

The node potential worsened L1 far beyond the ≤100 target (-1,114) and also
lost L2/L3/full.  The only improvement is conditional L3|L2, which cannot
compensate for the prefix loss.  The pre-registered `full <= 2,136` negative
condition holds; per the issue, **permanently stop the edge-weight family** and
do not create parameter/structure variants.

## Stage2

- run `stage2_9eb1b8bd09f9417eb799b7fc9f78c28e`, 1000 epochs, single card, exit 0
- SID `b5c1e2ab...`, collision `0.0486797`
- gate 1; K ∈ [4.44e-13, 0.9485]; W 7,156 edges; max 1; export differing 0
- target digest `6a3cb1f2...`; stage2_metrics written.

## Stage3

- count-only `Dec-12-2026_23-02-10`, 150 epochs, n_eval 24,772
- `stage3_count_only=true`; layer_hits present; no trace/predictions required
- Stage2 hashes unchanged after Stage3 (`changed=0`)
- No Stage4/R2/replay/second seed.
