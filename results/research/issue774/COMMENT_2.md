## Final result — COMPLETED

**C1 locked version.** `git diff c61390c0de -- model/*.py geokernel_ffl.py curvdiff_ffl.py
graphcoord.py graphffl.py train_rqvae.py` is empty; the only tree diff is the
declaration-only `target_identity.json` key repair recorded in the first comment. Frozen
target `e2db5b28…` re-hashed on disk. Evidence: `results/research/issue774/C1_LOCKED_VERSION.json`.

**C2 Stage2 (existing immutable run, not re-run).** `stage2_3e15705f89f74534b43ca5f4e30f0794`,
exit 0, 4-rank, per-rank 1024, global 4096, 1000 epochs, seed 42. SID
`d2e901bedcb2443f346ec486a036c5bac3f06b49d963c45219d586732abffbff`; collision L1/L2/L3
`0.974400 / 0.267285 / 0.024995`; occupancy `254/256/256`; `l1_hard_er 14.42253179897652`;
L1 P/N `0.073712 / 0.005111`; conditional log enrichment `2.426046` bits; kernel mean
`0.965694`, enhanced/damped `41.0629% / 58.9370%`, asymmetric edges `135,118`, kernel audit
max drift `0.0`. `conditional_g3` recorded `MISSING` (no surviving formula; not filled).

**C3 SID gate.** `allow=true`, `collision 0.024994960693408563 < 0.40`,
`quant_error 0.1119` (warning, above 0.035–0.100 diagnostic band), `effective_rank 7.96`
(limit 8.0). Per CLAUDE.md §89 only collision is a hard gate.

**C4 Stage3.** Canonical `stage3_start` MCP dispatch, `world_size=4`, per-rank 1024,
global 4096, 150/150 epochs, seed 42, beam 20, same-run step-by-step beam (no replay).
Generation `results/stage3_T5Train/TIGER_2018_graphffl_geokernel_rq/logs/Amazon_2018_Instruments/Dec-07-2026_00-17-40`:
`test_final.json` has `archive_binding`, `archive_binding_sha256`, `stage3_checkpoint_sha256`
(`c9c6d437…`); four prediction shards 24,772 rows; `decode_trace.npz`,
`decode_trace_manifest.json`, `decode_trace_table.csv`, table meta present;
`rank_mismatches=0`.

**C5 Stage4 + R2.** `stage4_audit`: `PASS=1/1`, `archive_ready=true`, run `verdict=PASS`,
`issues=[]`. R2 six-piece archive at `r2:genrec/402/`, ledger entry `402` with 52 file
checksums (uploader ran `verify_upload(..., require_table=True)`).

**C6 Comparison (`> 2,279.00` required).**

| item | value |
|---|---:|
| hits@10 | **2,437 / 24,772** |
| Recall@10 | **0.09837720006458905** |
| gate | 2,279.00 |
| verdict | **PASS (+158, +6.93%)** |

Recomputed three ways and identical: `test_final.json`; independent four-shard reduction
with `tools/iteration/analysis.py::reduce_predictions`; `decode_trace.npz` hit column.

Paired (same rows): +130 vs `#700` r1 (2307), +231 vs r2 (2206), +113 vs r3 (2324), +116 vs
`#683` (2321), +344 vs base_rq (2093); −113 vs R2 163 (2550), −129 vs R2 123 (2566).
Layer diagnostics: first loss L1/L2/L3/full `13,686 / 7,503 / 497 / 649`; `L2|L1 = 0.3232`,
`L3|L2 = 0.8613`; zero-hit share `0.5525 / 0.8554 / 0.8754 / 0.9016`; `er = 14.4225`.

**Five-motif K_geo overview (best pre-K_geo → best K_geo directed):** wedge 2,611 → 2,541;
m4 2,404 → 2,368; m3 2,468 → 2,377; recip 2,372 → 2,266; **ffl 2,328 → 2,437**. ffl is the
only motif where the kernel beats the motif's own best non-K_geo result; do not port K_geo
to the other four as-is. Remaining gap: L2 is the dominant first-loss layer and
`L2|L1 = 0.323`; the next mechanism should target second-layer discrimination. Under §19g
this mechanism is final: no ablation, no tuning, no second seed.

**Infra.** FROZEN respected: no protected path changed since `102c45fb7` (git diff empty,
worktree clean); trainer hash `83618216…` matches `test_final.json`.

Evidence: `results/research/issue774/{VERDICT,REPORT,RUN_LOG}.md`, `STAGE3_ANALYSIS.json`
(sha256 `904ea392…`), `REPLAY_REDUCTION.json`, `C1_LOCKED_VERSION.json`,
`C3_SID_QUALITY.json`, `stage2_metrics.json`; audit
`results/research/stage4/audits/audit_20261206T132847Z.json` (sha256 `5c6d5784…`).
Commit `5c3ea59ea4386a17e45be8c85e85a525b9c7f6f6`.
