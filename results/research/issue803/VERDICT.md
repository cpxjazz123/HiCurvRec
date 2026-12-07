# Issue #803 verdict — K_geo v14 graphrecip full run: **FAIL** (2,191 vs gate 2,234.33)

**INFRA_MODE = FROZEN.** Implemented at locked `270694c8e3`; tree diff 0 files, `model/*.py` zero diff,
frozen target sha `61032662…` matches the sidecar. No tuning, no second seed, no ablation;
Stage2/3 only through `stage2_start`/`stage3_start`.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | tree == `270694c8e3`, `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 model byte-equal; sha256 identical | **PASS** |
| C2 | Stage2 full: 4-rank logs, SID SHA, collisions, occupancy, P/N/C, `l1_hard_er` non-null, kernel drift 0.0 | `stage2_metrics.json/.log`; run `stage2_e01eeb79…`, exit 0, 1000/1000 epochs, global 4096, SID `8946d3e6…`, collisions `0.975408 / 0.349325 / 0.041121`, occupancy `[244,255,256]`, `l1_hard_er 19.37736`, drift **0.0** | **PASS** |
| C3 | SID gate `allow` with exact numbers | collision `0.0411207 < 0.40`, quant error `0.0649662`, effective rank `4.41219` | **PASS** |
| C4 | clean 4-rank Stage3, same-run trace, bindings, `rank_mismatches=0` | generation `Dec-07-2026_15-40-09`: 150/150, beam 20, `rank_mismatches=0`, checkpoint `fec98ffc…`, binding `bf58b292…`; trace + manifest + table + shards; independent reduction `match=true`; SID-chain `PASS` | **PASS** |
| C5 | Stage4 `PASS`, `archive_ready`, `issues=[]`; R2 archive + ledger | `audit_20261207T044918Z.json`: `PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive + ledger | **PASS** |
| C6 | comparison on 24,772 rows with paired deltas, first-loss, conditionals, independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`: hits **2,191**, R@10 **0.08844663**, NDCG@10 **0.06551361**; paired vs all 10 references; first-loss `13,173/7,342/1,337/729`; `L2|L1 0.36701`, `L3|L2 0.68593` | **PASS** |

## Result

**Negative against the frozen gate.** `2,191 < 2,234.33` (−43.33); +5 over v13 (#800, 2,186) — a
materially new target (Procrustes vs v13 `0.05238`) that did not move the recall level — and −75 below
v9 (#772, 2,266). The failure localises again to L1: first-loss L1 `13,173` (v13 `12,853`), while the
conditional `L2|L1` (`0.36701`) is the highest of this family. The #802 field repair worked as designed
in kernel space; it did not translate into reciprocal recall.

This single run is the verdict under §19g; no rerun, no seed change, no tuning. The #719 gate remains
unmet on graphrecip; the graphffl (5/5) stage is not authorised by this issue.
