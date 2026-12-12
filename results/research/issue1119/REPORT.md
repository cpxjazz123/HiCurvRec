# Issue #1119 report - recip v48 signed per-mode spectral pilot

## Run identity

- Stage2: `stage2_01eeef9979614db28575a18d7a3f5a86`
- SID SHA `01c8e0bf...`; target `12d3d630...`
- Stage3: single GPU, 150 epochs, beam 20, COUNT_ONLY
- Stage3 checkpoint SHA `90554aca...`
- Stage2 changed after Stage3: **0** (SID, checkpoint, export manifest, archive binding)

## Stage3 result

| metric | value |
|---|---:|
| n_eval | 24,772 |
| recall@5 | 0.061037 |
| recall@10 | 0.072743 |
| ndcg@5 | 0.052406 |
| ndcg@10 | 0.056134 |
| L1 hits | 9,849 |
| L2 hits | 2,884 |
| L3 hits | 2,274 |
| full hits | **1,802** |
| L1 first-loss | 14,923 |
| L2 first-loss | 21,888 |
| L3 first-loss | 22,498 |
| L2 \| L1 | 0.292822 |
| L3 \| L2 | 0.788488 |

Phase 1 recip k64 baseline: full **2,136**, recall@10 **0.086226**.
v48 is **negative**: `1,802 < 2,136` (delta **-334** hits; recall@10 delta
**-0.01348**). L1 is also below the Phase 1 L1 threshold (`9,849 < 11,604`).

v48 is similar to v47 (`1,845` full; `9,929` L1) and better than v46 (`1,727`;
`8,670` L1), but still below baseline.

## Stage2 diagnostics

- collision `0.042532`
- occupancy: L1 unique 253 / max 154; L2 256 / 231; L3 256 / 128
- export `differing_items=0`, `same_l3=1.0`
- target coverage `0.206813`
- archive binding `f3923b9a...`

## Decision

Negative; do **not** stop the long-term Ricci-Diffusion line.  Do not tune
filter coefficients, curvature type, or step size.  The next hypothesis must be
a different non-parameter mechanism (e.g. heat-kernel operator), with a fresh
first-stage preregistration and white-box review.  No Stage4/R2/replay or
repeat run.
