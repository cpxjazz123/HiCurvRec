## Full run complete — K_geo v14 graphrecip **FAIL** at 2,191 hits (gate 2,234.33)

**INFRA_MODE = FROZEN.** Ran the locked `270694c8e3` tree only (tree diff 0 files; `model/*.py`
byte-identical; frozen target `61032662…` matches `target_identity.json`). Stage2/3/4 via the MCP
tools; no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_e01eeb79ef2743de8b9c62da732108d7`: exit 0, world 4 × per-rank 1024 = global 4096,
1000/1000 epochs, seed 42, KMeans `random_state=42`, source digest `d4b2ed24…`.
SID `8946d3e6…`; collisions L1/L2/L3 `0.975408 / 0.349325 / 0.041121`; occupancy `[244,255,256]`;
`l1_hard_er 19.37736`; P/N `0.110770 / 0.005716`; enrichment `1.34129` bits; L3 refinement `0.81099`
bits; kernel audit min/q50/max `0.6391/0.9875/1.3081`, enhanced 49.02%, **drift 0.0**.

**C3 gate**: `allow=true`, collision `0.0411207 < 0.40`, quantisation error `0.0649662`,
effective rank `4.41219`, no warnings.

**C4 Stage3** `Dec-07-2026_15-40-09`: clean MCP 4-rank DDP, batch 1024/rank (global 4096), 150/150
epochs, seed 42, beam 20, in-test trace, **`rank_mismatches=0`**.
`hits = 2,191 / 24,772`; `Recall@10 = 0.08844663329565638`; `Recall@5 = 0.07217826578394962`;
`NDCG@10 = 0.06551360606123574`. Checkpoint `fec98ffc…`, binding `bf58b292…`, merged trace
`7d243049…`; independent reduction `match=true`; SID-chain cross-check `PASS`.

**C5 Stage4/R2**: `verdict=PASS`, `archive_ready=true`, `issues=[]` (`audit_20261207T044918Z.json`);
R2 six-piece archive `r2:genrec/416/` (52 files), ledger updated.

**C6 comparison (paired, same rows)**: vs #719 mean `2,234.33` → **−43.33 FAIL**; seed A `2,104` (+87),
seed B `2,227` (−36), seed C `2,372` (−181); stage1 `2,282` (−91); **v9 `2,266` (−75)**;
**v13 `2,186` (+5; 371 gained / 366 lost)**; v8 `2,163` (+28); v7 `2,164` (+27); base_rq `2,093`
(+98); R2 163 `2,550` (−359); R2 123 `2,566` (−375). First-loss L1/L2/L3/full
`13,173 / 7,342 / 1,337 / 729`; `L2|L1 = 0.36701` (v13 `0.35473`), `L3|L2 = 0.68593` (v13 `0.67975`).

**Reading (negative).** The #802 field repair held (enhanced 49.02%, median 0.9875, kernel drift 0)
and produced a materially new target (Procrustes vs v13 `0.05238`), yet recall stayed at the v13
level: +5 hits, and L1 first-loss rose to `13,173`. The reciprocal bottleneck is L1, not the balance
of the kernel distribution. Single frozen run is the verdict (§19g): no rerun, no seed change, no
tuning; the #719 gate remains unmet and graphffl is not authorised by this issue.

Evidence: `results/research/issue803/` (`CONTRACT.md`, `REPORT.md`, `VERDICT.md`, `RUN_LOG.md`,
`stage2_metrics.json`, `C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`,
`SID_CHAIN_CHECK.json`, `R2_UPLOAD.log`, `PROGRESS.json`).
