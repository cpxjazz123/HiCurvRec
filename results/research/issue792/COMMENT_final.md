## Second segment complete — graphm3 K_geo v11 full run, gate **FAIL at 2,297 / 2,301.33**

**INFRA_MODE = FROZEN.** Ran the audited tree at `0c2b3655c9` only: `git diff 0c2b3655c9 HEAD`
on the tree and the frozen target is empty; the trainer hash-checks the target `dbb89d94…`
against its sidecar; `model/*.py` unchanged. No mechanism or protocol edit, no tuning, no second
seed, no ablation.

**C2 Stage2** `stage2_52625d218fc2484693c497faff5e1598`: exit 0, 4-rank DDP, `per-rank=1024`,
accumulation 1, `global=4096`, 1000/1000 epochs, seed 42; admission smoke `entry` PASS,
`behavior_graph` NOT_APPLICABLE. SID `81ae1435…`: L1/L2/L3 collision
`0.976214/0.434086/0.072667`, occupancy `236/256/256`, `l1_hard_er 16.174541`,
L1 P/N `0.115897/0.007165`, enrichment `1.790353` bits, `l3_refinement_gain_bits 1.073552`.
Kernel recomputed `[0.483652, 1.071741]`, q25/q50/q75 `0.8395/0.9117/0.9632`, mean `0.891380`,
enhanced `8.10%` / damped `91.90%`, drift `0.0`. Record written before Stage3
(`stage2_metrics/81ae1435….json`, sha256 `7e49138f…`).

**C3 gate**: `sid_quality` → `allow=true`, collision `0.0727 < 0.40`; quant `0.061`, rank `4.20`
inside the diagnostic band, no warnings.

**C4 Stage3** clean MCP 4-card DDP (`per-rank=1024`, `global=4096`, 150 epochs, seed 42,
beam 20), generation `Dec-07-2026_12-38-36`, same-run trace (`rank_mismatches=0`),
`stage3_checkpoint_sha256 fcdccd9a…`, `archive_binding_sha256 5f13f34b…`, predictions (4 shards),
`decode_trace.npz` / manifest / table all present.

**Result (same 24,772 rows)**

| metric | value |
|---|---:|
| hits@10 | **2,297** |
| Recall@10 | **0.09272565800096884** |
| Recall@5 / NDCG@10 | 0.07407556919102212 / 0.0686129664138275 |
| gate `#653` (three-seed mean) | 2,301.33 |
| delta | **−4.33 (−0.0175 pp) → FAIL** |
| vs `#653` seeds A/B/C | −70 / +60 / −3 |
| vs `stage1_579` / `v7_763` / `v5_756` | −69 / −80 / +1 |
| vs base_rq / R2 163 / R2 123 | +204 / −253 / −269 |

Layers: first loss L1/L2/L3/full `12,033/8,344/1,249/849`; `L2|L1 0.3450`,
`L3|L2 0.7158` (v5 0.6972, v7 0.7342); SID L3 collision `0.072667`; `l1_hard_er 16.1745`.

**C5 Stage4** `verdict=PASS`, `archive_ready=true`, `issues=[]`
(`results/research/stage4/audits/audit_20261207T014831Z.json`); R2 archived as `r2:genrec/410/`
(52 files, ledger key `410`).

**C6 recomputation**: `tools/iteration/analysis.reduce_predictions` reproduces all four headline
metrics exactly (`REPLAY_REDUCTION.json`); `SID_CHAIN_CHECK.json` matches the §63 record field by
field; `replay.py::write` under `replay/` passes its reduction and artefact checks.

**Knowledge increment.** The v11 mechanism is not recall-positive on the triangle motif: −4.33
against the #653 seed mean, −69/−80 against the stage-1/v7 arms. The candidate lies inside the
seed spread (−70…+60) but misses the mean gate; with §19g forbidding a second seed the measured
result stands. The m3 layer signature is mixed (L3 improves over v5, full-SID costs 849), so the
failure is not a single-layer collapse. Across #786 (`+118` wedge), #788 (`+34` m4) and this run
(`−4.3` m3), the transfer is motif-dependent: a better target coordinate is not sufficient on m3,
and the next iteration must diagnose the triangle-motif interaction with the quantiser rather than
re-tune kernel constants (none were tuned). The 4/5 `graphrecip` stage is not authorised by this
issue.

Evidence: `results/research/issue792/{CONTRACT,RUN_LOG,REPORT,VERDICT}.md`, `stage2_metrics.json`,
`C3_SID_QUALITY.json`, `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`,
`replay/`, `R2_UPLOAD.log`, `infra_snapshot_{start,end}.json`.
