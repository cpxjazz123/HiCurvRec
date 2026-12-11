# Issue #1064 report — v27 implementation

## What was built

- New tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v27_l3refine_rq`, copied from v26.
- v26 L1 path and Phase 1 target are retained unchanged.
- `v27_l3refine.py`: gated L3 cost bias (`lambda3=0.08`), applied only on
  graph-unusual target contexts; the base L3 Sinkhorn assignment stays intact.
- Export-compatible model hook installs v26 L1 and v27 L3 from the frozen target
  and canonical graph; no L3 buffers are stored in the checkpoint.

## Verification

| check | result |
|---|---|
| candidate tests | **86 passed** |
| model files | 4/4 byte-identical |
| Phase 1 target | digest `49c1d01c...` |
| g=0 L3 | equal to base VQLayer bitwise |
| L1/L2 | layer objects unchanged by `install_l3` |
| mutations | 5/5 killed |
| export-load smoke | L1GraphBiasVQ + L3GraphBiasVQ load successfully |

No training or recall claim; H5 remains UNTESTED.
