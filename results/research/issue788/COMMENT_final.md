## Second segment complete — graphm4 K_geo v11 full run, **gate PASS at 2,340 / 2,306**

**INFRA_MODE = FROZEN.** Ran the audited tree at `db35fd1b89` only: `git diff db35fd1b89 HEAD`
on the tree and the frozen target is empty; the trainer hash-checks the target `c56094b4…`
against its sidecar; `model/*.py` unchanged. No mechanism or protocol edit, no tuning, no second
seed, no ablation.

**C2 Stage2** `stage2_252a87b8df114ef6b9656f274c87b49c`: exit 0, 4-rank DDP, `per-rank=1024`,
accumulation 1, `global=4096`, 1000/1000 epochs, seed 42; admission smoke `entry` PASS,
`behavior_graph` NOT_APPLICABLE. Graph coordinate loss engaged from `RAMP_START_EPOCH=500`.
SID `eb334168…`: L1/L2/L3 collision `0.974904/0.346100/0.035376`, occupancy `249/256/256`,
`l1_hard_er 11.811661`, L1 P/N `0.073753/0.006244`, enrichment `2.034301` bits,
`l3_refinement_gain_bits 0.843271`. Kernel recomputed `[0.768711, 1.052848]`, q25/q50/q75
`0.9164/0.9380/0.9723`, mean `0.946326`, enhanced `13.16%` / damped `86.84%`, drift `0.0`.
Record written before Stage3 (`stage2_metrics/eb334168….json`, sha256 `2be2e290…`).

**C3 gate**: `sid_quality` → `allow=true`, collision `0.0354 < 0.40`; quant `0.086`, rank `7.92`
inside the diagnostic band, no warnings.

**C4 Stage3** clean MCP 4-card DDP (`per-rank=1024`, `global=4096`, 150 epochs, seed 42,
beam 20), generation `Dec-07-2026_12-03-58`, same-run trace (`rank_mismatches=0`),
`stage3_checkpoint_sha256 3f9b321d…`, `archive_binding_sha256 89650e39…`, predictions (4 shards),
`decode_trace.npz` / manifest / table all present.

**Result (same 24,772 rows)**

| metric | value |
|---|---:|
| hits@10 | **2,340** |
| Recall@10 | **0.09446148877765219** |
| Recall@5 / NDCG@10 | 0.07581139996770547 / 0.07056500560942103 |
| gate `#495` | 2,306 |
| delta | **+34 (+0.137 pp) → PASS** |
| vs stage-1 `#663` | −64 |
| vs v5 `#754` | −28 |
| vs `#740` | −24 |
| vs `curvdiff` (2,313) | +27 |
| vs base_rq / R2 163 / R2 123 | +247 / −210 / −226 |

Layers: first loss L1/L2/L3/full `11,967/8,596/1,116/753`; `L2|L1 0.3287` (baseline 0.3410),
`L3|L2 0.7349` (baseline 0.7059, v5 0.7162) — the m4 field wins at the L3 code.

**C5 Stage4** `verdict=PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T011316Z.json`); R2 archived as `r2:genrec/409/`
(52 files, ledger key `409`).

**C6 recomputation**: `tools/iteration/analysis.reduce_predictions` reproduces all four headline
metrics exactly (`REPLAY_REDUCTION.json`); `SID_CHAIN_CHECK.json` matches the §63 record field by
field; `replay.py::write` under `replay/` passes its reduction and artefact checks.

**Knowledge increment.** The v11 mechanism transfers to graphm4 and clears its gate without any
refit; the m4 calibration's smaller gain makes the field mild (`mean 0.946`), so the gain appears
at the L3 code (1,116 first-losses vs baseline 1,288) rather than at L1. The remaining 24–64-hit
gap to the m4 experts is much smaller than the wedge arm's gap. Per the issue's next-step clause,
`graphm3` (3/5) preparation is now authorised.

Evidence: `results/research/issue788/{CONTRACT,RUN_LOG,REPORT,VERDICT}.md`, `stage2_metrics.json`,
`C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`,
`replay/`, `R2_UPLOAD.log`, `infra_snapshot_{start,end}.json`.
