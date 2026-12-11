# Issue #1062 report — v26 implementation

## What was built

- New candidate tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v26_l1assign_rq`,
  copied from the frozen Phase 1 recip tree.
- `v26_l1assign.py`: two-scale graph weights, neighbour context from the frozen
  Phase 1 target, and an additive L1 cost bias.
- Trainer wiring: the base `GraphTarget` remains unchanged; the wrapper is
  installed only on `rq.vq_layers[0]`; batch ids are supplied at train, audit and
  export call sites.
- `model/*.py` 4/4 byte-identical.

## Verification

| check | result |
|---|---|
| Phase 1 target digest | `49c1d01c...` equals the frozen identity |
| g=0 L1 path | equal to base `VQLayer` bitwise |
| real graph weights | 230,728 edges; local 138,154 (exact 1), long 92,574; range [0.8469, 1.1956] |
| L1 scope | only `vq_layers[0]` replaced; L2/L3 objects unchanged |
| mutations | 5/5 checks killed |
| candidate tests | **76 passed** |

No Stage2/SID/Stage3/Stage4/R2 was run. The recall hypothesis H6 remains
UNTESTED and needs a separate single-card training authorization.
