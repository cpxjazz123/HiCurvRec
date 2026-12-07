## Second segment complete — graphm3 K_geo v12 full run, gate **FAIL at 2,187 / 2,301.33**

**INFRA_MODE = FROZEN.** Ran the audited tree at `5a0b67b0a4` only: `git diff 5a0b67b0a4 HEAD`
on the tree and the frozen target is empty; the trainer hash-checks the target `7a56959f…`
(digest `a0955d49…`) against its sidecar; `model/*.py` unchanged. No mechanism or protocol edit,
no tuning, no second seed, no ablation.

**C2 Stage2** `stage2_9a3b869693574d2e9e118c1f031b1439`: exit 0, 4-rank DDP, `per-rank=1024`,
accumulation 1, `global=4096`, 1000/1000 epochs, seed 42; admission smoke `entry` PASS,
`behavior_graph` NOT_APPLICABLE. SID `112c2a09…`: L1/L2/L3 collision
`0.976315/0.445575/0.072768`, occupancy `235/256/256`, `l1_hard_er 12.926623`,
L1 P/N `0.099225/0.007676`, enrichment `2.358628` bits, `l3_refinement_gain_bits 1.090492`.
Kernel unchanged from #794 (`[0.855169, 1.123861]`, mean `0.990809`, enhanced `47.61%`,
`asymmetry 0`), drift `0.0`. Record written before Stage3
(`stage2_metrics/112c2a09….json`, sha256 `41f7d508…`).

**C3 gate**: `sid_quality` → `allow=true`, collision `0.0728 < 0.40`; quant `0.061`, rank `4.11`
inside the diagnostic band, no warnings.

**C4 Stage3** clean MCP 4-card DDP (`per-rank=1024`, `global=4096`, 150 epochs, seed 42,
beam 20), generation `Dec-07-2026_13-30-29`, same-run trace (`rank_mismatches=0`),
`stage3_checkpoint_sha256 fe80c933…`, `archive_binding_sha256 c8a57b84…`.

**Result (same 24,772 rows)**

| metric | value |
|---|---:|
| hits@10 | **2,187** |
| Recall@10 | **0.08828516066526723** |
| Recall@5 / NDCG@10 | 0.07137090263200388 / 0.06671328460958371 |
| gate `#653` (three-seed mean) | 2,301.33 |
| delta | **−114.33 (−0.4616 pp) → FAIL** |
| vs `#653` seeds A/B/C | −180 / −50 / −113 |
| vs `stage1_579` / `v7_763` / `v11_792` / `v5_756` | −179 / −190 / −110 / −109 |
| vs base_rq / R2 163 / R2 123 | +94 / −363 / −379 |

Layers: first loss L1/L2/L3/full `11,801/8,812/1,185/787`; `L2|L1 0.3206` (weakest in the
comparison), `L3|L2 0.7151`; SID L3 collision `0.072768`; `l1_hard_er 12.9266`.

**C5 Stage4** `verdict=PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T024002Z.json`); R2 archived as `r2:genrec/411/`
(52 files, ledger key `411`).

**C6 recomputation**: `tools/iteration/analysis.reduce_predictions` reproduces all four headline
metrics exactly (`REPLAY_REDUCTION.json`); `SID_CHAIN_CHECK.json` matches the §63 record field by
field; `replay.py::write` under `replay/` passes its reduction and artefact checks.

**Key observation.** The v12 target's content digest `a0955d49…` is identical to the v7 target's,
and the v7/v12 trainer constants match; v7's generation scored 2,377 on that same target while
this fresh run scored 2,187. The 190-hit spread is Stage2/Stage3 run variance under the frozen
single-seed protocol — larger than the distance to the gate. Under §19g a second seed is
forbidden, so the measurement stands, but it cannot separate v12, v11 and the gate on graphm3.
The mechanism's design targets (v7/wedge fidelity to machine precision) were met; the recall
outcome is dominated by the training run, not by the target. The 4/5 `graphrecip` stage is not
authorised by this issue.

Evidence: `results/research/issue795/{CONTRACT,RUN_LOG,REPORT,VERDICT}.md`, `stage2_metrics.json`,
`C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`,
`replay/`, `R2_UPLOAD.log`, `infra_snapshot_{start,end}.json`.
