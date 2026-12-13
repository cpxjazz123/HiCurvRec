## #1167 implementation/offline verification

Implemented `v62_prefanchor_l3diff` in
`stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq`; no training was run.

- `|A|=4281`, `|~A|=5641`; anchor degree mass `0.800037`.
- v61 moved rows `1580`; tail intersection `155`; tail moved `155`; tail
  fraction `0.0274774`; tail relative norm `0.0556997`.
- Full four-code export: `9,922/9,922` unique; anchor full-tuple mismatches
  `0`; tail L1/L2 mismatches `0/0`; `g1_check` pass.
- Candidate tests: `94 passed`.
- No Stage2/SID/Stage3/Stage4/R2, no rerank, no postprocess.
