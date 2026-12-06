## Second segment complete — full Stage2/3/4 run, gate FAIL at 2,428 / 2,451

**INFRA_MODE = FROZEN.** Ran the audited tree at `f94338f89a` only: `git diff f94338f89a HEAD`
on the tree is empty, the run snapshot `src/` is byte-identical for `model/*.py`,
`geokernel_v10_wedge.py`, `graphcoord.py`, `zero_diag.py`, `curvdiff_mixed.py`, and the frozen
target `9909529d…` (digest `4b8c1b35…`) hash-checked in the trainer. No mechanism or protocol edit,
no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_f19e67d73dc544268e5c8d21bd1ccecc`: exit 0, 4-rank DDP, `per-rank=1024`,
accumulation 1, `global=4096`, 1000/1000 epochs, seed 42; admission smoke `entry` PASS,
`behavior_graph` NOT_APPLICABLE. Graph coordinate loss engaged from `RAMP_START_EPOCH=500`
(epoch 975: `graph_loss=0.00454`, weight `0.019`, valid rows 824.3, coverage 0.9991).
SID `488b4ece…`: L1/L2/L3 collision `0.975408/0.348115/0.037291`, occupancy `244/256/256`,
`l1_hard_er 18.889044`, L1 P/N `0.107944/0.005715`, enrichment `2.899307` bits,
`l3_refinement_gain_bits 0.854117`. Kernel recomputed `[0.205776, 1.128355]`, mean `0.753297`,
enhanced `22.08%` / damped `77.92%`, drift `0.0`. Record written before Stage3
(`stage2_metrics/488b4ece….json`, sha256 `920ecdc2…`).

**C3 gate**: `sid_quality` → `allow=true`, collision `0.0373 < 0.40`; quant `0.127` and effective
rank `11.42` outside the diagnostic band → warnings only (§89).

**C4 Stage3** via clean MCP 4-card DDP (`per-rank=1024`, `global=4096`, 150 epochs, seed 42,
beam 20), generation `Dec-07-2026_10-31-26`, same-run step-by-step trace (`rank_mismatches=0`),
`stage3_checkpoint_sha256 8631206d…`, `archive_binding_sha256 60b984e1…`, predictions (4 shards),
`decode_trace.npz` / manifest / table all present.

**Result (same 24,772 rows)**

| metric | value |
|---|---:|
| hits@10 | **2,428** |
| Recall@10 | **0.09801388664621347** |
| gate `#501` | 2,451 |
| delta | **−23 (−0.093 pp) → FAIL** |
| vs v9 `#778` | +13 |
| vs v5 `#751` | −113 |

Layers: first loss L1/L2/L3/full `12,548/7,753/1,278/765`; `L2|L1 0.3658` (v9 0.3493, v5 0.3728),
`L3|L2 0.7142` (v9 0.7563, v5 0.7187). `l1_hard_er 18.889`; SID L3 collision `0.03729`.
Paired: `#501` −23 (472 gained / 495 lost), v5 −113 (405/518), v9 +13 (441/428), v1 −50,
`#739` −31, `#604` −183, `#579` −182, `#647` −150, base_rq +335, R2 163 −122, R2 123 −138.

**C5 Stage4** `verdict=PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261206T234204Z.json`); R2 archived as `r2:genrec/407/`
(52 files, ledger key `407`).

**C6 recomputation**: `tools/iteration/analysis.reduce_predictions` over the four shards
reproduces all four headline metrics exactly (`REPLAY_REDUCTION.json`); the analyzer's `sid_chain`
equals the §63 record field by field (`SID_CHAIN_CHECK.json`). `replay.py::write` also ran; its
independent-reduction and artefact checks PASS, while its four `sid_chain` rows log `expected=None`
because that writer reads a nested `catalogue` block absent from the §63 flat schema — the record
itself was not rewritten.

**Knowledge increment (no tuning applied).** Reproducing v5's kernel field much more closely
(v10 vs v5 Pearson `0.9878` / Spearman `0.9925`; v9 vs v5 `0.0016` / `0.0488`) recovers only 13 of
v9's 126 lost hits, so the joint `D_full` term plus the released damping floor explain only part of
v5's advantage (H10 REFUTED). v10 is better than v9 at L1→L2 but worse at L2→L3, so the remaining
deficit is in the second→third code quantisation (H11 SUPPORTED); the remaining 113 hits cannot be
split between kernel-tail shape and single-seed variation without violating §19g.

Evidence: `results/research/issue784/{CONTRACT,RUN_LOG,REPORT,VERDICT}.md`, `stage2_metrics.json`,
`C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`,
`replay/`, `R2_UPLOAD.log`, `infra_snapshot_{start,end}.json`. Because the 2,451 gate was not
cleared, the issue's own next-step clause does **not** authorise the `graphm4` `K_geo v10`
migration; the next iteration should target L2→L3 per H11. Closing as COMPLETED with a negative
scientific verdict (experiment failure ≠ task failure, no rerun of the same mechanism).
