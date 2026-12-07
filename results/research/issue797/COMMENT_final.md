## Full run complete — K_geo v13 graphm3 **PASS** at 2,344 hits (gate 2,301.33)

**INFRA_MODE = FROZEN.** Ran the locked `dccc6ffd58` tree only (tree diff 0 files; `model/*.py`
byte-identical to the copy source; frozen target `d9ae3212…` matches `target_identity.json`).
Stage2/3/4 went through the MCP tools, no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_0e4e2b77ba4d4d65944b4f253a4ee91f`: exit 0, world 4 × per-rank 1024 = global 4096,
1000/1000 epochs, seed 42, KMeans `random_state=42`, source digest `e1945a66…`.
SID `413609db…`; collisions L1/L2/L3 `0.975912 / 0.437714 / 0.079319`; occupancy `[239,256,256]`;
`l1_hard_er 13.17249`; P/N `0.089738 / 0.006813`; enrichment `1.49955` bits; L3 refinement
`1.05655` bits; kernel audit min/q50/max `0.6975/0.9909/1.1653`, **drift 0.0**.

**C3 gate**: `allow=true`, collision `0.0793187 < 0.40`, quantisation error `0.0591661` (band
`0.035–0.100`), effective rank `4.04618` (< 8.0), no warnings.

**C4 Stage3** `Dec-07-2026_14-15-35`: clean MCP 4-rank DDP, batch 1024/rank (global 4096), 150/150
epochs, seed 42, beam 20, in-test trace, **`rank_mismatches=0`**.
`hits = 2,344 / 24,772`; `Recall@10 = 0.09462296140804134`; `Recall@5 = 0.07682060390763766`;
`NDCG@10 = 0.07090287693916843`. Checkpoint `f0bd6c5a…`, archive binding `baa1ce71…`, recovered
decode trace `26a8228a…`; independent reduction `match=true`; SID-chain cross-check `PASS`.

**C5 Stage4/R2**: `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T032622Z.json`);
R2 six-piece archive `r2:genrec/413/` (52 files), ledger updated.

**C6 comparison (paired, same rows)**: vs #653 mean `2,301.33` → **+42.67 PASS**; seed A `2,367` (−23),
seed B `2,237` (+107), seed C `2,300` (+44); stage1 `2,366` (−22); v7 `2,377` (−33);
**v12 `2,187` (+157; 459 gained / 302 lost)**; v11 `2,297` (+47); v5 `2,296` (+48); base_rq `2,093`
(+251); R2 163 `2,550` (−206); R2 123 `2,566` (−222). First-loss L1/L2/L3/full
`12,305 / 8,279 / 979 / 865`; `L2|L1 = 0.33593` (v12 `0.32064`), `L3|L2 = 0.76624` (v12 `0.71508`).
The gain over v12 lands exactly on the diagnosed weakness — conditional L2 survival — and the fresh
Stage2 SID (L3 collision 0.0793) is the changed target, not a rerun of v12's.

Evidence: `results/research/issue797/` (`CONTRACT.md`, `REPORT.md`, `VERDICT.md`, `RUN_LOG.md`,
`stage2_metrics.json`, `C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`,
`SID_CHAIN_CHECK.json`, `R2_UPLOAD.log`, `PROGRESS.json`).
