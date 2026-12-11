# Issue #1059 layer diagnosis

Source: `decode_trace.npz` from the same Stage3 run; no replay was used.

## Raw layer counts

| layer | Phase 1 recip | v24 recip | delta |
|---|---:|---:|---:|
| L1 survived | 11,604 | 9,957 | -1,647 |
| L2 survived | 3,732 | 3,229 | -503 |
| L3 survived | 2,788 | 2,515 | -273 |
| full hit@10 | 2,136 | 1,953 | -183 |

## Conditional retention

| transition | Phase 1 | v24 | delta |
|---|---:|---:|---:|
| L2 \| L1 | 0.3216 | 0.3243 | +0.0027 |
| L3 \| L2 | 0.7471 | 0.7789 | +0.0318 |

## Interpretation

1. The dominant regression is at L1: 1,647 fewer first-level survivors.
2. L2/L3 conditional retention is not the primary loss; v24 is slightly better
   conditioned on surviving the previous layer.
3. The full-SID deficit (-183) is smaller than the L1 deficit because the later
   layers recover part of the L1 damage.
4. Failure signal: v24's edge multiplier perturbs the coarse L1 assignment
   enough to move the correct item out of the first-level beam, while its effect
   on refinement is closer to the baseline.
5. Next mechanism must act on L1 assignment/coverage rather than applying
   another global edge-weight transform. This is the required input for the
   next-version implementation issue.

## Reproduction

- v24 trace: `results/stage3_T5Train/TIGER_2018_graphrecip_v24_edgeweight_active_rq/logs/Amazon_2018_Instruments/Dec-12-2026_00-52-23/decode_trace.npz`
  sha256 `151869ca8836dc9b1996cce45cf65a0591bc1c753242d057a17cd2efd5200e0a`
- Phase 1 trace: `results/stage3_T5Train/TIGER_2018_graphrecip_k64_base_rq/logs/Amazon_2018_Instruments/Dec-10-2026_05-53-27/decode_trace.npz`
  sha256 `6480cf5a8c360b03e91656a3bf3c5680f66ea2932e2df24f4b3f63fde7fa5584`
- formula reused from `results/research/issue1053/diagnose_v23_harm.py::layer_hits_from_trace`
