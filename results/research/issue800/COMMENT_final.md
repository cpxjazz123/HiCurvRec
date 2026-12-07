## Full run complete — K_geo v13 graphrecip **FAIL** at 2,186 hits (gate 2,234.33)

**INFRA_MODE = FROZEN.** Ran the locked `4d8bf350b0` tree only (tree diff 0 files; `model/*.py`
byte-identical; frozen target `0cdccbb0…` matches `target_identity.json`). Stage2/3/4 via the MCP
tools; no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_6020f4904b3d4e95af6906a7545115f7`: exit 0, world 4 × per-rank 1024 = global 4096,
1000/1000 epochs, seed 42, KMeans `random_state=42`, source digest `e7d0f23f…`.
SID `22c60ef3…`; collisions L1/L2/L3 `0.975307 / 0.370893 / 0.047974`; occupancy `[245,256,256]`;
`l1_hard_er 18.55776`; P/N `0.111981 / 0.006034`; enrichment `1.67776` bits; L3 refinement
`0.87245` bits; kernel audit min/q50/max `0.1401/0.7771/1.2291`, 98.07% damped, **drift 0.0**.

**C3 gate**: `allow=true`, collision `0.0479742 < 0.40`, quantisation error `0.0672293`,
effective rank `4.68830`, no warnings.

**C4 Stage3** `Dec-07-2026_14-56-30`: clean MCP 4-rank DDP, batch 1024/rank (global 4096), 150/150
epochs, seed 42, beam 20, in-test trace, **`rank_mismatches=0`**.
`hits = 2,186 / 24,772`; `Recall@10 = 0.08824479250766995`; `Recall@5 = 0.07100758921362829`;
`NDCG@10 = 0.06580531416578575`. Checkpoint `2977bc86…`, binding `a92a02d7…`, merged trace
`68fab9aa…`; independent reduction `match=true`; SID-chain cross-check `PASS`.

**C5 Stage4/R2**: `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T040639Z.json`);
R2 six-piece archive `r2:genrec/414/` (52 files), ledger updated.

**C6 comparison (paired, same rows)**: vs #719 mean `2,234.33` → **−48.33 FAIL**; seed A `2,104` (+82),
seed B `2,227` (−41), seed C `2,372` (−186); stage1 `2,282` (−96); **v9 `2,266` (−80)**;
v8 `2,163` (+23); v7 `2,164` (+22); base_rq `2,093` (+93); R2 163 `2,550` (−364); R2 123 `2,566` (−380).
First-loss L1/L2/L3/full `12,853 / 7,691 / 1,354 / 688`; `L2|L1 = 0.35473`, `L3|L2 = 0.67975`.

**Reading (negative).** The #799 risk materialised: the v11 affine envelope damps 98.07% of reciprocal
edges (mean `0.7194` vs v9 `1.0706`), raising the L1 first-loss to `12,853` (v13 m3 `12,305`) while the
conditional `L2|L1` improves to `0.35473`. Net −48 vs the #719 mean and −80 vs v9. Single frozen run is
the verdict (§19g): no rerun, no seed change, no tuning.

Evidence: `results/research/issue800/` (`CONTRACT.md`, `REPORT.md`, `VERDICT.md`, `RUN_LOG.md`,
`stage2_metrics.json`, `C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`,
`SID_CHAIN_CHECK.json`, `R2_UPLOAD.log`, `PROGRESS.json`).
