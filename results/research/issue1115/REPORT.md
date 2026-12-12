# Issue #1115 report - recip v46 curvature-time pilot

## Run identity

- Stage2: `stage2_fc1412f687d744b094e55a3140a32c96`
- SID SHA `3f7f47d6...`; target `fbf4b6f1...`
- Stage3: single GPU, 150 epochs, beam 20, COUNT_ONLY
- Stage3 checkpoint SHA `bf5f4ebd...`
- Stage2 changed after Stage3: **0** (SID, checkpoint, export manifest, archive binding)

## Stage3 result

| metric | value |
|---|---:|
| n_eval | 24,772 |
| recall@5 | 0.057767 |
| recall@10 | 0.069716 |
| ndcg@5 | 0.050354 |
| ndcg@10 | 0.054187 |
| L1 hits | 8,670 |
| L2 hits | 2,608 |
| L3 hits | 2,186 |
| full hits | **1,727** |
| L1 first-loss | 16,102 |
| L2 first-loss | 22,164 |
| L3 first-loss | 22,586 |
| L2 \| L1 | 0.300807 |
| L3 \| L2 | 0.838190 |

Phase 1 recip k64 baseline: full **2,136**, recall@10 **0.086226**.
v46 is **negative**: `1,727 < 2,136` (delta **-409** hits; recall@10 delta
**-0.01651**). L1 is also below the Phase 1 L1 threshold (`8,670 < 11,604`).

## Stage2 diagnostics

- collision `0.043741`
- occupancy: L1 unique 254 / max 127; L2 256 / 218; L3 256 / 90
- export `differing_items=0`, `same_l3=1.0`
- target coverage `0.206813`
- archive binding `9cf38e7c...`

## Decision

Negative; do **not** stop the long-term Ricci-Diffusion line.  Do not tune
alpha/curvature/step-size.  The next hypothesis must be a different non-parameter
mechanism, for example a per-node spectral filter / heat-kernel operator, with a
fresh first-stage preregistration and white-box review.  No Stage4/R2/replay or
repeat run.
