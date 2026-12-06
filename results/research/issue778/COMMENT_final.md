## Full-run result — COMPLETED (negative on the recall gate)

**C1 locked version.** `git diff d9ea39bb56 -- model/*.py geokernel_v9_wedge.py zero_diag.py
curvdiff_mixed.py train_rqvae.py` is empty; frozen target
`7468a2ea547174cdfffa2ed5a07006f41a11bcd1707c34c1bec631f42387a3a2` re-hashed on disk.

**C2 Stage2.** `stage2_f6418e1794514f418b4d2eb5c2ba04a0`, exit 0, 4-rank DDP, per-rank 1024,
accum 1, global 4096, 1000 epochs, seed 42. SID
`0a45851ea22db7ede366b9eaa198212422d9e2176388ae2aa0c4398de7c87992`; collision L1/L2/L3
`0.974703 / 0.322213 / 0.031848`; occupancy `251/256/256`; `l1_hard_er 15.858088449473522`;
L1 P/N `0.093573 / 0.005901`; enrichment `2.656833` bits; kernel audit max drift `0.0`.

**C3 SID gate.** `allow=true`, `collision 0.03184841765773028 < 0.40`; quant_error `0.1089`
and effective_rank `8.72` are warning-only diagnostics under CLAUDE.md §89.

**C4 Stage3.** Canonical MCP 4-GPU DDP, per-rank 1024 / global 4096, 150/150 epochs, seed 42,
beam 20, same-run trace. Generation
`results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v9_rq/logs/Amazon_2018_Instruments/Dec-07-2026_01-15-41`;
`test_final.json` has `archive_binding`, `archive_binding_sha256 c232b2a2…`,
`stage3_checkpoint_sha256 4d5e2108…`; predictions + `decode_trace.npz`/manifest/table/merge
present; `rank_mismatches=0`.

**C5 Stage4 + R2.** `stage4_audit`: `PASS=1/1`, `archive_ready=true`, run `verdict=PASS`,
`issues=[]`. R2 six-piece archive `r2:genrec/404/`, ledger entry 404 with 52 files.

**C6 Recall gate — FAIL.**

| item | value |
|---|---:|
| hits@10 | **2,415 / 24,772** |
| Recall@10 | **0.09748910059744874** |
| gate (#501 Euclidean baseline) | 2,451 |
| verdict | **FAIL: −36 hits (−1.47%)** |

Recomputed three ways and identical: `test_final.json`, independent four-shard reduction
(`tools/iteration/analysis.py::reduce_predictions`), and the `decode_trace.npz` hit column.

Paired (same rows): vs #501 −36 (429 gained / 465 lost), vs v5 #751 **−126** (408/534), vs
v1 #741 −63, vs #739 −44, vs #604 −196, vs #579 −195, vs #647 −163, vs base_rq +322, vs
R2 163 −135, vs R2 123 −151.

Layer diagnostics: first loss L1/L2/L3/full `12,638 / 7,896 / 1,033 / 790` (v5:
`12,070 / 7,967 / 1,332 / 862`); `L2|L1 0.3493` (v5 `0.3728`), `L3|L2 0.7563` (v5 `0.7187`);
zero-hit `0.5102 / 0.8289 / 0.8706 / 0.9025`; `er 15.8581`.

**Next-step decision.** The gate is not met, so the planned `graphm4` v9 transition is not
justified by this result. Under CLAUDE.md §19g this single run is final: no tuning, no second
seed, no ablation. The measured knowledge increment: v9 improves L1 survival over #501 and
`L3|L2` over v5, but loses `L2|L1` and L3/full conversion, and v5's 257-knot map still leads
by 126 hits. Any further wedge work must be a new mechanism design, not a rerun.

Evidence: `results/research/issue778/{VERDICT,REPORT,RUN_LOG}.md`, `STAGE3_ANALYSIS.json`
(sha256 `b10c012c…`), `REPLAY_REDUCTION.json` (sha256 `83796190…`), `stage2_metrics.json`
(sha256 `7270519b…`), `C3_SID_QUALITY.json`; audit
`results/research/stage4/audits/audit_20261206T142501Z.json` (sha256 `ba40821a…`).
Commit `0afacee4d`.
