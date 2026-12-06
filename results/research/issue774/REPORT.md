# Issue #774 report — directed graphffl K_geo full run (5/5)

Generation: `results/stage3_T5Train/TIGER_2018_graphffl_geokernel_rq/logs/Amazon_2018_Instruments/Dec-07-2026_00-17-40`
Stage2 run: `stage2_3e15705f89f74534b43ca5f4e30f0794` (immutable, not re-run)
SID sha256: `d2e901bedcb2443f346ec486a036c5bac3f06b49d963c45219d586732abffbff`
Stage3 checkpoint sha256: `c9c6d4372d0111b761653fb33fb7f5c16956465b60164e48556e74d0de7195b5`

## Headline

Recomputed independently from the four persisted `predictions/rank*.jsonl` files with
`tools/iteration/analysis.py::reduce_predictions` (24,772 rows), and separately from
`decode_trace.npz` — the two agree exactly.

| metric | value |
|---|---:|
| hits@10 | **2,437 / 24,772** |
| Recall@10 | **0.09837720006458905** |
| Recall@5 | 0.07827385758114 |
| NDCG@10 | 0.07342044289006003 |
| frozen gate (`#700` three-run mean) | 2,279.00 |
| verdict | **PASS, 2437 > 2279.00 (+158 hits, +6.93%)** |

Protocol: 4-rank DDP, per-rank batch 1,024, global 4,096, 150 epochs, seed 42, beam 20,
single run with in-test step-by-step beam (`decode_trace` written by the same run).

## Paired comparison (same 24,772 rows, trace row order)

| reference | ref hits | Δ hits | Δ pp | gained | lost |
|---|---:|---:|---:|---:|---:|
| `#700` ffl r1 (2307) | 2,307 | +130 | +0.5248 | 503 | 373 |
| `#700` ffl r2 (2206) | 2,206 | +231 | +0.9325 | 558 | 327 |
| `#700` ffl r3 (2324) | 2,324 | +113 | +0.4562 | 490 | 377 |
| `#683` directedcurv (2321) | 2,321 | +116 | +0.4683 | 535 | 419 |
| base_rq (2093) | 2,093 | +344 | +1.3887 | 954 | 610 |
| R2 163 graphcoord (2550) | 2,550 | −113 | −0.4562 | 406 | 519 |
| R2 123 beh (2566) | 2,566 | −129 | −0.5207 | 655 | 784 |

The candidate is above every ffl-family reference and below the two strongest R2 arms.

## Layer diagnostics (from `decode_trace.npz`)

| item | value |
|---|---:|
| first loss L1 / L2 / L3 / full-SID | 13,686 / 7,503 / 497 / 649 |
| conditional L2 given L1 | 0.32320043297853146 |
| conditional L3 given L2 | 0.8612894222718392 |
| zero-hit share L1 / L2 / L3 / full | 0.5525 / 0.8554 / 0.8754 / 0.9016 |
| Stage2 `l1_hard_er` | 14.42253179897652 |
| Stage2 SID collision L1 / L2 / L3 | 0.974400 / 0.267285 / 0.024995 |
| decode-trace `rank_mismatches` | 0 |

## Five-motif unified kernel overview

Best pre-K_geo result vs best K_geo directed result per motif (all 2018, all 24,772 rows):

| motif | best pre-K_geo | best K_geo directed | Δ |
|---|---:|---:|---:|
| wedge | 2,611 (`graphwedge_orthogeospec_rq`) | 2,541 (`geokernel_v5`) | −70 |
| m4 | 2,404 (`graphm4_overlapdamp_v2_rq`) | 2,368 (`geokernel_v5`) | −36 |
| m3 | 2,468 (`graphm3_rq`) | 2,377 (`geokernel_v7`) | −91 |
| recip | 2,372 (`graphrecip_rq`) | 2,266 (`geokernel_v9`) | −106 |
| ffl | 2,328 (`graphffl_magnetic_rq`) | **2,437 (this run)** | **+109** |

Sources: `motif_scan_pre_stage3.json`, `motif_kgeo_scan.json`, this generation's trace.

## Next-step recommendations (no tuning, no re-run of this mechanism)

1. **ffl is the only motif where the K_geo kernel's directed action beats the motif's own
   best non-K_geo result and the frozen gate.** Keep this generation as the ffl reference.
2. **Do not port K_geo to the other four motifs as-is**: on wedge/m4/m3/recip it is below
   their best pre-K_geo results by 36–106 hits, so the negative transfer is measured, not
   assumed. Next iterations on those motifs should keep their own best mechanism.
3. **The candidate's remaining gap is downstream of L1 survival**: L2 is the dominant
   first-loss layer (7,503 rows) and `L2|L1 = 0.323`, while `L3|L2 = 0.861`. A future
   mechanism aiming at the R2 163/123 level should target second-layer discrimination;
   re-weighting the first-layer graph kernel is already saturated here.
4. Under CLAUDE.md §19g this result is final for the mechanism: no ablation, no parameter
   search, no second seed.

## Archive and audit

- Stage4: `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/stage4/audits/audit_20261206T132847Z.json`).
- R2: `r2:genrec/402/`, ledger entry `402` with 52 recorded file checksums
  (`results/research/issue139/r2_ledger.json`); upload log `R2_UPLOAD.log`.
