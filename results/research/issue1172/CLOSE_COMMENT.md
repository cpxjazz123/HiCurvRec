## #1172 closure

- Stage3 trainer SHA is recorded and matches `test_final`:
  `80bf54f1e165b6dc872dc62388e656240448ca282ae599ce6971c12042104f24`.
- v63 hypothesis submitted: **cell-locked curvature suffix transport**.
  - v62's 155 target rows amplify to 5,586 L3 SID changes and 17.51% of Stage3
    target events; H1 is refuted as sole cause.
  - v63 preserves the complete per-`(L1,L2)` suffix multiset; only row order
    inside each cell changes; zero flow is bitwise Phase 1.
  - offline prototype: 11 tests passed; no training.
  - pre-registered gates: `L1 >= 11,604`, `full > 2,136`; `L1 <` is
    `V63_PREFIX_LEAK`.
- No Stage2/Stage3/Stage4/R2 run, rerank, postprocess or tuning.
