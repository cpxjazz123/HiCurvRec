# Issue #1061 layer diagnosis

Source: same-run `decode_trace.npz` from the v25 Stage3 run. No replay.

## Raw layer counts

| layer | Phase 1 recip | v24 recip | v25 recip | v25 - Phase 1 | v25 - v24 |
|---|---:|---:|---:|---:|---:|
| L1 survived | 11,604 | 9,957 | 10,309 | -1,295 | +352 |
| L2 survived | 3,732 | 3,229 | 3,325 | -407 | +96 |
| L3 survived | 2,788 | 2,515 | 2,543 | -245 | +28 |
| full hit@10 | 2,136 | 1,953 | 2,028 | -108 | +75 |

## Conditional retention

| transition | Phase 1 | v24 | v25 |
|---|---:|---:|---:|
| L2 \| L1 | 0.32161 | 0.32429 | 0.32253 |
| L3 \| L2 | 0.74705 | 0.77888 | 0.76481 |

## Interpretation

1. v25 recovers **352 of the 1,647 L1 survivors** lost by v24 (21.4%),
   and improves full hits by 75. It is a real improvement over v24, not noise.
2. It still leaves **1,295 L1 survivors** below Phase 1. The remaining deficit
   is still L1-dominated, so the issue's positive criterion (`full > 2,136`
   with L1 recovered toward 11,604) is not met.
3. Conditional refinement is close to Phase 1: `L2|L1` 0.32253 vs 0.32161,
   `L3|L2` 0.76481 vs 0.74705. v25 gives up only 0.0018/0.0141 versus v24's
   slight conditional advantage.
4. SID change diagnostics: v25 changes 99.70% of L1 prefixes versus Phase 1,
   and 53.50% versus v24. The kernel is live (local preservation moves half of
   v24's L1 codes), but the v25 target family still replaces the Phase 1 target
   support. The residual L1 loss is therefore not attributable only to the
   long-range kernel.
5. Negative branch: stop. No other motif, Stage4, R2, replay, second seed, or
   repeated run was executed. The next mechanism should preserve the Phase 1
   target-builder identity first, then test an L1 assignment signal; another
   global edge-weight transform is not indicated.
