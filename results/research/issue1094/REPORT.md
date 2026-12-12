# Issue #1094 report - recip v38 two-hop pilot

## Result: NEGATIVE, stop two-hop family

| metric | Phase 1 | v36 | v38 | Δ vs Phase 1 |
|---|---:|---:|---:|---:|
| full hits@10 | 2,136 | 2,142 | **2,096** | **-40** |
| R@10 | 0.0862264 | 0.0864686 | 0.0846117 | -0.0016147 |
| L1 | 11,604 | 13,141 | 11,408 | -196 |
| L2 | 3,732 | 4,723 | 3,623 | -109 |
| L3 | 2,788 | 3,101 | 2,685 | -103 |
| L3\|L2 | 0.74705 | 0.65657 | 0.74110 | -0.00595 |

Two-hop paths increased long-range edges (W2 added 101,352; W' 108,508 edges)
but reduced all layer hits.  The pre-registered condition `full <= 2,136` holds.
Stop the two-hop family; do family-level review, no parameter variants.

## Stage2

- run `stage2_48c40d2d07154d268f946137832efaa6`, 1000 epochs, single card, exit 0
- SID `4f1a884f...`, collision `0.0514009`
- gate 1; W1 7,156; W2 added 101,352; W' 108,508; max 1; min positive
  0.0164; symmetric/zero diagonal; export `differing_items=0`
- target digest `8cbc7154...`; stage2_metrics written.
- Metadata fields missing from the trainer's first summary were recomputed from
  the saved two-hop target/graph/calibration; no retraining, no metric changed.

## Stage3

- count-only `Dec-12-2026_20-02-45`, 150 epochs, n_eval 24,772,
  `stage3_count_only=true`, layer_hits present.
- Stage2 hashes unchanged after Stage3 (`changed=0`).
- No Stage4/R2/replay/second seed.
