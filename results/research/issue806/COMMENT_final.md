## Full run complete — K_geo v15 graphrecip **FAIL** at 2,165 hits (gate 2,234.33)

**INFRA_MODE = FROZEN.** Ran the locked `7ef58419ec` tree only (tree diff 0 files; `model/*.py`
byte-identical; frozen target `cb0b1963…` matches `target_identity.json`). Stage2/3/4 via the MCP
tools; no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_34201dbe888d4edea0cf07380adeca9b`: exit 0, world 4 × per-rank 1024 = global 4096,
1000/1000 epochs, seed 42, KMeans `random_state=42`, source digest `57695b5a…`.
SID `69e74ccc…`; collisions L1/L2/L3 `0.975005 / 0.381274 / 0.049688`; occupancy `[248,256,256]`;
`l1_hard_er 17.92756`; P/N `0.110568 / 0.006168`; enrichment `1.19901` bits; L3 refinement `0.89688`
bits; kernel audit min/q50/max `0.6186/0.9891/1.3412`, enhanced 49.39%, **drift 0.0**.

**C3 gate**: `allow=true`, collision `0.0496876 < 0.40`, quantisation error `0.0641832`,
effective rank `4.06642`, no warnings.

**C4 Stage3** `Dec-07-2026_16-22-37`: clean MCP 4-rank DDP, batch 1024/rank (global 4096), 150/150
epochs, seed 42, beam 20, in-test trace, **`rank_mismatches=0`**.
`hits = 2,165 / 24,772`; `Recall@10 = 0.08739706119812692`; `Recall@5 = 0.07133053447440658`;
`NDCG@10 = 0.06524421070498729`. Checkpoint `596148f2…`, binding `397239b5…`, merged trace
`b09da7eb…`; independent reduction `match=true`; SID-chain cross-check `PASS`.

**C5 Stage4/R2**: `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T053137Z.json`);
R2 six-piece archive `r2:genrec/417/` (52 files), ledger updated.

**C6 comparison (paired, same rows)**: vs #719 mean `2,234.33` → **−69.33 FAIL**; seed A `2,104` (+61),
seed B `2,227` (−62), seed C `2,372` (−207); stage1 `2,282` (−117); v9 `2,266` (−101);
v14 `2,191` (**−26**); v13 `2,186` (−21); v8 `2,163` (+2); v7 `2,164` (+1); base_rq `2,093` (+72);
R2 163 `2,550` (−385); R2 123 `2,566` (−401). First-loss L1/L2/L3/full
`12,719 / 7,637 / 1,552 / 699`; `L2|L1 = 0.36638`, `L3|L2 = 0.64855`.

**Reading (negative).** The signed local term removed the v14/v9 anti-correlation in kernel space
(#805: Pearson `−0.6884 → −0.0684`) and produced a materially new target (Procrustes vs v14
`0.48379`), but the recall did not improve: −26 vs v14, −21 vs v13, −101 vs v9. L1 first-loss fell to
`12,719` (v14 `13,173`) while L3 first-loss rose to `1,552` (v14 `1,337`) — the far-edge enhancement
shifted errors to the deeper levels. Single frozen run is the verdict (§19g): no rerun, no seed
change, no tuning; the #719 gate remains unmet and graphffl is not authorised by this issue.

Evidence: `results/research/issue806/` (`CONTRACT.md`, `REPORT.md`, `VERDICT.md`, `RUN_LOG.md`,
`stage2_metrics.json`, `C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`,
`SID_CHAIN_CHECK.json`, `R2_UPLOAD.log`, `PROGRESS.json`).
