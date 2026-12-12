# Issue #1117 report - recip v47 curvature spectral pilot

## Run identity

- Stage2: `stage2_83786a1236f44e868db5901d271e4f45`
- SID SHA `475fdfbe...`; target `6e78269d...`
- Stage3: single GPU, 150 epochs, beam 20, COUNT_ONLY
- Stage3 checkpoint SHA `7fd0c22d...`
- Stage2 changed after Stage3: **0** (SID, checkpoint, export manifest, archive binding)

## Stage3 result

| metric | value |
|---|---:|
| n_eval | 24,772 |
| recall@5 | 0.062167 |
| recall@10 | 0.074479 |
| ndcg@5 | 0.053835 |
| ndcg@10 | 0.057797 |
| L1 hits | 9,929 |
| L2 hits | 2,945 |
| L3 hits | 2,336 |
| full hits | **1,845** |
| L1 first-loss | 14,843 |
| L2 first-loss | 21,827 |
| L3 first-loss | 22,436 |
| L2 \| L1 | 0.296606 |
| L3 \| L2 | 0.793209 |

Phase 1 recip k64 baseline: full **2,136**, recall@10 **0.086226**.
v47 is **negative**: `1,845 < 2,136` (delta **-291** hits; recall@10 delta
**-0.01175**). L1 is also below the Phase 1 L1 threshold (`9,929 < 11,604`).

v47 is better than v46 (`1,727` full; `8,670` L1) but still below baseline.

## Stage2 diagnostics

- collision `0.043439`
- occupancy: L1 unique 253 / max 164; L2 256 / 272; L3 256 / 106
- export `differing_items=0`, `same_l3=1.0`
- target coverage `0.206813`
- archive binding `cf43998a...`

## Decision

Negative; do **not** stop the long-term Ricci-Diffusion line.  Do not tune
filter coefficients, alpha, curvature type, or step size.  The next hypothesis
must be a different non-parameter mechanism, for example a per-mode/signed
spectral filter or a heat-kernel operator, with fresh first-stage
preregistration and white-box review.  No Stage4/R2/replay or repeat run.
