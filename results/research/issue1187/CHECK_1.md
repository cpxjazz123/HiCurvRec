# Issue #1187 checks

| requirement | evidence |
|---|---|
| candidate copied from base | `stage2_RQ-VAE/TIGER_2018_graphrecip_v64_tri_forman_rq` |
| Forman curvature formula | `v64_target.forman_curvature`; same-degree triangle test |
| gradient transport formula | `v64_target.curvature_gradient` |
| zero-flow bitwise T0 | `test_triangle_only_graph_has_zero_flow_and_bitwise_t0`, `test_no_triangle_graph_has_zero_flow` |
| target SHA/digest | `TARGET_MANIFEST.json`, `target_identity.json` |
| model unchanged | `model/*.py` diff empty |
| full candidate tests | `80 passed in 62.55s` |
| no training/eval | not run |
