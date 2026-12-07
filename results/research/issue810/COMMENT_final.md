## Full run complete — K_geo v16 graphrecip **FAIL by 0.33 hits** at 2,234 (gate 2,234.33)

**INFRA_MODE = FROZEN.** Ran the locked `fe6a06c261` tree only (tree diff 0 files; `model/*.py`
byte-identical; frozen target `b70ebfa1…` matches `target_identity.json`). Stage2/3/4 via the MCP
tools; no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_b8ff9245354641f2871dd5df26d3ac67`: exit 0, world 4 × per-rank 1024 = global 4096,
1000/1000 epochs, seed 42, KMeans `random_state=42`, source digest `46d92fca…`.
SID `13942a94…`; collisions L1/L2/L3 `0.974803 / 0.366761 / 0.042129`; occupancy `[250,255,256]`;
`l1_hard_er 19.60207`; P/N `0.112668 / 0.005748`; enrichment `2.39892` bits; L3 refinement `0.87574`
bits; kernel audit min/q50/max `0.5940/0.9688/1.5692`, enhanced 46.42%, **drift 0.0**.

**C3 gate**: `allow=true`, collision `0.0421286 < 0.40`, quantisation error `0.0781716`,
effective rank `6.64045`, no warnings.

**C4 Stage3** `Dec-07-2026_16-59-08`: clean MCP 4-rank DDP, batch 1024/rank (global 4096), 150/150
epochs, seed 42, beam 20, in-test trace, **`rank_mismatches=0`**.
`hits = 2,234 / 24,772`; `Recall@10 = 0.09018246407233974`; `Recall@5 = 0.07266268367511707`;
`NDCG@10 = 0.0670064782458488`. Checkpoint `a433b491…`, binding `2238a7d6…`, merged trace
`5c2bea03…`; independent reduction `match=true`; SID-chain cross-check `PASS`.

**C5 Stage4/R2**: `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T061201Z.json`);
R2 six-piece archive `r2:genrec/418/` (52 files), ledger updated.

**C6 comparison (paired, same rows)**: vs #719 mean `2,234.33` → **−0.33 (FAIL, strict `>`)**;
seed A `2,104` (+130), seed B `2,227` (+7), seed C `2,372` (−138); stage1 `2,282` (−48);
v9 `2,266` (−32); **v15 `2,165` (+69)**; v14 `2,191` (+43); v13 `2,186` (+48);
v8 `2,163` (+71); v7 `2,164` (+70); base_rq `2,093` (+141); R2 163 `2,550` (−316);
R2 123 `2,566` (−332). First-loss L1/L2/L3/full `12,956 / 7,431 / 1,427 / 724`;
`L2|L1 = 0.37111` (highest of the reciprocal family), `L3|L2 = 0.67457`.

**Reading.** The v16 mechanism delivered exactly the intended field: the graphrecip kernel is the v9
kernel to Pearson 0.9999 / Procrustes 0.0075, and the recall jumped +69 over v15. The fresh run lands
**0.33 hits (one third of a single hit) below** the #719 three-run mean, so under the strict gate it
is a FAIL; it is also 32 hits below v9's own run. The kernel is no longer the limiting factor — the
remaining gap is Stage2/Stage3 run variance at a v9-equivalent target (the same phenomenon observed
between #795/#797). Per §19g the single frozen run is the verdict: no rerun, no tuning, no seed
change; graphffl (5/5) is not authorised by this issue.

Evidence: `results/research/issue810/` (`CONTRACT.md`, `REPORT.md`, `VERDICT.md`, `RUN_LOG.md`,
`stage2_metrics.json`, `C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`,
`SID_CHAIN_CHECK.json`, `R2_UPLOAD.log`, `PROGRESS.json`).
