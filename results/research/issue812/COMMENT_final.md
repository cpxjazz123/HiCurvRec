## Full run complete — K_geo v17 graphrecip **2,120 hits (FAIL the #719 gate by 114.33)**

**INFRA_MODE = FROZEN.** Ran only the locked `5139c87844` tree (tree diff 0; `model/*.py`
byte-identical; frozen target `87ebc61b…` matches `target_identity.json`). Stage2/3/4 via the MCP
tools; no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_1892a0282a0542f4ac3dd76bfb46a957`: exit 0, world 4 × per-rank 1024 = global
4096, 1000/1000 epochs, seed 42, KMeans `random_state=42`, source digest `8f8f6795…`.
SID `c6435fdf…`; collisions L1/L2/L3 `0.975307 / 0.363334 / 0.045757`; occupancy `[245,256,256]`;
`l1_hard_er 18.45916`; P/N `0.105401 / 0.005710`; enrichment `0.99410` bits; L3 refinement `0.84514`
bits; kernel audit min/q50/max `0.626378/0.992519/1.597217`, enhanced 49.44%, **drift 0.0**.

**C3 gate**: `allow=true`, collision `0.0457569 < 0.40`, quantisation error `0.0660881`,
effective rank `4.77638`, no warnings.

**C4 Stage3** `Dec-07-2026_18-40-38`: clean MCP 4-rank DDP, batch 1024/rank (global 4096), 150/150
epochs, seed 42, beam 20, in-test trace, **`rank_mismatches=0`**.
`hits = 2,120 / 24,772`; `Recall@10 = 0.08558049410624899`; `Recall@5 = 0.06882770870337478`;
`NDCG@10 = 0.06360042895290634`. Checkpoint `2891bca2…`, binding `7e4daefe…`, merged trace
`db939672…`; independent reduction `match=true`; SID-chain `PASS`.

**C5 Stage4/R2**: `verdict=PASS`, `archive_ready=true`, `issues=[]`
(`audit_20261207T075054Z.json`); R2 six-piece archive `r2:genrec/420/` (52 files), ledger updated.

**C6 comparison (paired, same rows)**: vs #719 mean `2,234.33` → **−114.33 (FAIL)**; seed A `2,104`
(+16), seed B `2,227` (−107), seed C `2,372` (−252); stage1 `2,282` (−162); v9 `2,266` (−146);
**v16 `2,234` (−114)**; v15 `2,165` (−45); v14 `2,191` (−71); v13 `2,186` (−66); v8 `2,163` (−43);
v7 `2,164` (−44); base_rq `2,093` (+27); R2 163 `2,550` (−430); R2 123 `2,566` (−446).
First-loss L1/L2/L3/full `13,218 / 7,505 / 1,125 / 804`; `L2|L1 = 0.35044`, `L3|L2 = 0.72215`.

**Reading.** v17 delivered the intended kernel field but lost 114 hits vs v16 and 146 vs v9. The SID
diagnostics moved the wrong way for recall (enrichment `2.3989 → 0.9941` bits, L3 collision
`0.042129 → 0.045757`), so the target shift degraded prefix structure. H4 is REFUTED. Per §19g the
single frozen run is the verdict: no rerun, no tuning, no seed change, no `graphffl` authorization.

Evidence: `results/research/issue812/` (`CONTRACT.md`, `REPORT.md`, `VERDICT.md`, `RUN_LOG.md`,
`C1_LOCK.json`, `stage2_metrics.json`, `C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`,
`REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`, `R2_UPLOAD.log`, `PROGRESS.json`).
