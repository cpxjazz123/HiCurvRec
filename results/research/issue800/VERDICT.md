# Issue #800 verdict — K_geo v13 graphrecip full run: **FAIL** (2,186 vs gate 2,234.33)

**INFRA_MODE = FROZEN.** Implemented at locked `4d8bf350b0`; tree diff 0 files, `model/*.py` zero diff,
frozen target sha `0cdccbb0…` matches the sidecar. No tuning, no second seed, no ablation;
Stage2/3 only through `stage2_start`/`stage3_start`.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | tree == `4d8bf350b0`, `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 model files byte-equal; sha256 identical | **PASS** |
| C2 | Stage2 full: 4-rank logs, SID SHA, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json/.log`; run `stage2_6020f490…`, exit 0, 1000/1000 epochs, global 4096, SID `22c60ef3…`, collisions `0.975307 / 0.370893 / 0.047974`, occupancy `[245,256,256]`, `l1_hard_er 18.55776`, P/N `0.111981 / 0.006034`, drift **0.0** | **PASS** |
| C3 | SID gate `allow` with exact numbers | `allow=true`, collision `0.0479742 < 0.40`, quant error `0.0672293`, effective rank `4.68830` | **PASS** |
| C4 | clean 4-rank Stage3, same-run trace, bindings, `rank_mismatches=0` | generation `Dec-07-2026_14-56-30`: 150/150, beam 20, `rank_mismatches=0`, checkpoint `2977bc86…`, binding `a92a02d7…`, SID `22c60ef3…`; trace + manifest + table + 4 shards; independent reduction `match=true`; SID-chain `PASS` | **PASS** |
| C5 | Stage4 `PASS`, `archive_ready`, `issues=[]`; R2 archive + ledger | `audit_20261207T040639Z.json`: `PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive logged, ledger updated | **PASS** |
| C6 | comparison on 24,772 rows with paired deltas, first-loss, conditionals, independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`: hits **2,186**, R@10 **0.08824479**, NDCG@10 **0.06580531**; paired vs all 10 references; first-loss `12,853/7,691/1,354/688`; `L2|L1 0.35473`, `L3|L2 0.67975` | **PASS** |

## Result

**Negative against the frozen gate.** `2,186 < 2,234.33` (−48.33); also below v9 #772 (`2,266`, −80)
and stage-1 #729 (`2,282`, −96); above seed A (`2,104`, +82), v7/v8 and base_rq. The failure localises
to L1: first-loss L1 `12,853` (v13 m3 `12,305`, recip v9 lower), while the conditional `L2|L1`
(`0.35473`) is the highest of this family — the damped reciprocal field (98.07% damped, mean `0.7194`)
removes first-level signal even though the second level improves when reached.

This single run is the verdict under §19g; no rerun, no seed change, no tuning. The diagnosis risk
recorded in #799 (mid-migration damping on a heavy-negative-tail score) materialised as the L1 loss.
