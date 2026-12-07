# Issue #806 verdict — K_geo v15 graphrecip full run: **FAIL** (2,165 vs gate 2,234.33)

**INFRA_MODE = FROZEN.** Implemented at locked `7ef58419ec`; tree diff 0 files, `model/*.py` zero diff,
frozen target sha `cb0b1963…` matches the sidecar. No tuning, no second seed, no ablation;
Stage2/3 only through `stage2_start`/`stage3_start`.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | tree == `7ef58419ec`, `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 model byte-equal | **PASS** |
| C2 | Stage2 full: 4-rank logs, SID SHA, collisions, occupancy, P/N/C, `l1_hard_er` non-null, kernel drift 0.0 | run `stage2_34201dbe…`, exit 0, 1000/1000 epochs, global 4096, SID `69e74ccc…`, collisions `0.975005 / 0.381274 / 0.049688`, occupancy `[248,256,256]`, `l1_hard_er 17.92756`, drift **0.0** | **PASS** |
| C3 | SID gate `allow` with exact numbers | collision `0.0496876 < 0.40`, quant error `0.0641832`, effective rank `4.06642` | **PASS** |
| C4 | clean 4-rank Stage3, same-run trace, bindings, `rank_mismatches=0` | generation `Dec-07-2026_16-22-37`: 150/150, beam 20, `rank_mismatches=0`, checkpoint `596148f2…`, binding `397239b5…`; trace + manifest + table + shards; reduction `match=true`; SID-chain `PASS` | **PASS** |
| C5 | Stage4 `PASS`, `archive_ready`, `issues=[]`; R2 archive + ledger | `audit_20261207T053137Z.json`: `PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive + ledger | **PASS** |
| C6 | comparison on 24,772 rows with paired deltas, first-loss, conditionals, independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`: hits **2,165**, R@10 **0.08739706**, NDCG@10 **0.06524421**; paired vs all 11 references; first-loss `12,719/7,637/1,552/699`; `L2|L1 0.36638`, `L3|L2 0.64855` | **PASS** |

## Result

**Negative against the frozen gate.** `2,165 < 2,234.33` (−69.33), −26 vs v14 (#803, 2,191), −21 vs
v13 (#800, 2,186), −101 vs v9 (#772, 2,266). The signed-curvature local term did what #805 measured in
kernel space — it removed the anti-ordering with v9 and produced a materially new target
(Procrustes vs v14 `0.48379`) — but the recall did not improve: L1 first-loss fell to 12,719 (v14
13,173) while L3 first-loss rose to 1,552 (v14 1,337), so the far-edge enhancement shifted errors to
the deeper SID levels. The single frozen run is the verdict under §19g; no rerun, no seed change, no
tuning. The #719 gate remains unmet on graphrecip and graphffl is not authorised.
