## #1167 implementation complete (offline only)

- Candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq` implements
  the fixed 80% visible-degree anchor and prefix-anchored L3 target/export.
- Tail gate: `|A|=4,281`, `|~A|=5,641`, `v61 moved=1,580`, intersection **155**,
  tail moved fraction `0.027477`, relative target norm `0.055700`; non-empty.
- Full four-code export: **9,922/9,922 unique**, anchor full-row mismatches 0,
  tail L1/L2 mismatches 0, G1 `0/0`.
- Diagnostics: Pearson `0.051968`, Spearman `0.051259`, zero-flow and
  Chebyshev-vs-expm checks pass; `model/*.py` 4/4 byte-identical.
- Tests: **94 passed**; no Stage2/SID/Stage3/Stage4 training or evaluation.
  The export check is offline only and uses archived v61 tail tokens as a
  surrogate, not a new SID export.
- v61 remains frozen.
