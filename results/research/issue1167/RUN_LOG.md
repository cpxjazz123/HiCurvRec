# Issue #1167 run log

1. Read the v62 hypothesis/gate from `#1166` and copied the audited v61 skeleton
   to `stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq`.
2. Added `v62_prefanchor`, `v62_operator`, `v62_l3diff`, `v62_target`,
   `v62_export`, `v62_wiring`, and the anchored export path.
3. Built the target offline from the audited v61 diffused base and the visible
   undirected anchor graph; no heat-kernel rerun and no training.
4. Verified `|A|=4281`, `|~A|=5641`, v61 intersection `155`, tail moved `155`,
   tail relative norm `0.0556996587`.
5. Ran the candidate test suite: `94 passed`.
6. Ran the real anchor-aware export check: `9,922/9,922` unique, anchor and
   tail L1/L2 mismatches `0`, `g1_check` pass.
7. Did not run Stage2, SID export, Stage3, Stage4, R2, rerank, or postprocess.
