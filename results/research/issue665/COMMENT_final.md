## #665 completed — FFL v2 migration is a negative result

**Official result:** **2,253 / 24,772** hits (`R@10 = 0.0909494591`), vs frozen FFL #498 **2,304** → **−51 hits (−0.2059 pp)**. The m4 gain (+98) does not transfer to directed FFL; v2 is motif-dependent (m4 +98, m3 −167, FFL −51).

### Evidence
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphffl_overlapdamp_v2_rq`; `model/*.py` byte-identical; provenance `results/research/issue665/PROVENANCE.json`.
- β=0 equivalence: `raw/coords/mu/sd/valid/item_ids/content_digest` equal `graphffl.build_arrays`; `zero_curve_all_equal=true`.
- Tests: 54 passed; 5/5 v2 mutations detected; grad_check PASS; 4-rank DDP PASS.
- Stage2: `stage2_bb8019d722534795a83d061eb6f2ca0f`, 1000 epochs, 4 ranks, collision `0.07438`, SID `a9ff36aa…`.
- Stage3 official: `Dec-05-2026_21-09-24`, 150 epochs, beam 20, four trace shards, `rank_mismatches=0`.
- Stage4: `audit_20261205T101920Z` **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/357/`**.

### Disclosure
A first generation `Dec-05-2026_20-53-14` produced 2,141 hits with a stale frozen trainer (`a0780…`) and no trace shards; it is rejected for archive/verdict. The official trace-complete run is `Dec-05-2026_21-09-24`. Both are below 2,304; the 112-hit spread is recorded as a reproducibility limit, not used to select a result.

### Verdict
`H1` motif-dependent **SUPPORTED**; `H2` universal gain **REFUTED**; `H3` β=0 equivalence **RESOLVED**; `H4` attribution **SUPPORTED**. Full table: `results/research/issue665/REPORT.md`, `VERDICT.md`. Result commit `e8259d8f3`.
