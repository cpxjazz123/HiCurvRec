## Second segment complete — full Stage2/3/4 run, **gate PASS at 2,569 / 2,451**

**INFRA_MODE = FROZEN.** Ran the audited tree at `3d3c8341b6` only: `git diff 3d3c8341b6 HEAD`
on the tree and the frozen target is empty; the trainer hash-checks the target `ecb222c6…`
against its sidecar; `model/*.py` unchanged. No mechanism or protocol edit, no tuning, no second
seed, no ablation.

**C2 Stage2** `stage2_95c70f95854047d499edf251395c0ad7`: exit 0, 4-rank DDP, `per-rank=1024`,
accumulation 1, `global=4096`, 1000/1000 epochs, seed 42; admission smoke `entry` PASS,
`behavior_graph` NOT_APPLICABLE. Graph coordinate loss engaged from `RAMP_START_EPOCH=500`.
SID `09e79a2d…`: L1/L2/L3 collision `0.975307/0.359303/0.038198`, occupancy `245/256/256`,
`l1_hard_er 18.760354`, L1 P/N `0.112950/0.006021`, enrichment `1.639116` bits,
`l3_refinement_gain_bits 0.891076`. Kernel recomputed `[0.160643, 1.167423]`, q25/q50/q75
`0.4603/0.7466/0.8951`, mean `0.671242`, enhanced `5.65%` / damped `94.35%`, drift `0.0`.
Record written before Stage3 (`stage2_metrics/09e79a2d….json`, sha256 `b342569e…`).

**C3 gate**: `sid_quality` → `allow=true`, collision `0.0382 < 0.40`; quant `0.128`, rank `11.65`
warnings only (§89).

**C4 Stage3** clean MCP 4-card DDP (`per-rank=1024`, `global=4096`, 150 epochs, seed 42,
beam 20), generation `Dec-07-2026_11-22-41`, same-run trace (`rank_mismatches=0`),
`stage3_checkpoint_sha256 6ac43b8c…`, `archive_binding_sha256 346b53d0…`, predictions (4 shards),
`decode_trace.npz` / manifest / table all present.

**Result (same 24,772 rows)**

| metric | value |
|---|---:|
| hits@10 | **2,569** |
| Recall@10 | **0.10370579686743098** |
| Recall@5 / NDCG@10 | 0.0826739868 / 0.0762816662 |
| gate `#501` | 2,451 |
| delta | **+118 (+0.476 pp) → PASS** |
| vs v5 `#751` | +28 |
| vs v10 `#784` | +141 |
| vs v9 `#778` | +154 |
| vs `#647` / `#579` / `#604` | −9 / −41 / −42 |

Layers: first loss L1/L2/L3/full `12,191/7,742/1,488/782`; `L2|L1 0.3846` (best in the family:
v5 0.3728, `#579` 0.3763, `#604` 0.3713), `L3|L2 0.6925` (v10 0.7142, v5 0.7187).
`l1_hard_er 18.760`; SID L3 collision `0.03820`. Paired: `#501` +118 (542 gained / 424 lost),
v5 +28 (454/426), v10 +141 (489/348), v9 +154 (530/376), v1 +91, `#739` +110, `#647` −9,
`#579` −41, `#604` −42, base_rq +476, R2 163 +19, R2 123 +3.

**C5 Stage4** `verdict=PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T003259Z.json`); R2 archived as `r2:genrec/408/`
(52 files, ledger key `408`).

**C6 recomputation**: `tools/iteration/analysis.reduce_predictions` reproduces all four headline
metrics exactly (`REPLAY_REDUCTION.json`); `SID_CHAIN_CHECK.json` matches the §63 record field by
field; `replay.py::write` under `replay/` passes its reduction and artefact checks.

**Knowledge increment.** The v5-faithful affine target (Procrustes `0.0634`) converts into recall:
`+141` over the v10 logistic and `+28` over the v5 lookup kernel itself. v11 now has the best
`L2|L1` of the family while its `L3|L2` is the weakest, so the remaining `41–42`-hit gap to the
expert arms and `9` to `#647` is in the second→third code step, not in far-edge damping. The
`enhanced_share 5.65%` deviation recorded in #785 is confirmed harmless.

Per the issue's next-step clause, the `graphm4` `K_geo v11` first-segment preparation is now
authorised. No tuning was applied (none was needed). Evidence:
`results/research/issue786/{CONTRACT,RUN_LOG,REPORT,VERDICT}.md`, `stage2_metrics.json`,
`C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`,
`replay/`, `R2_UPLOAD.log`, `infra_snapshot_{start,end}.json`.
