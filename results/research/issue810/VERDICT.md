# Issue #810 verdict — K_geo v16 graphrecip full run: **FAIL** (2,234 vs gate 2,234.33, −0.33)

**INFRA_MODE = FROZEN.** Implemented at locked `fe6a06c261`; tree diff 0 files, `model/*.py` zero diff,
frozen target sha `b70ebfa1…` matches the sidecar. No tuning, no second seed, no ablation;
Stage2/3 only through `stage2_start`/`stage3_start`.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | tree == `fe6a06c261`, `model/*.py` zero diff, target sha == sidecar | zero-file diff; 4/4 model byte-equal | **PASS** |
| C2 | Stage2 full: 4-rank logs, SID SHA, collisions, occupancy, P/N/C, `l1_hard_er` non-null, kernel drift 0.0 | run `stage2_b8ff9245…`, exit 0, 1000/1000 epochs, global 4096, SID `13942a94…`, collisions `0.974803 / 0.366761 / 0.042129`, occupancy `[250,255,256]`, `l1_hard_er 19.60207`, drift **0.0** | **PASS** |
| C3 | SID gate `allow` with exact numbers | collision `0.0421286 < 0.40`, quant error `0.0781716`, effective rank `6.64045` | **PASS** |
| C4 | clean 4-rank Stage3, same-run trace, bindings, `rank_mismatches=0` | generation `Dec-07-2026_16-59-08`: 150/150, beam 20, `rank_mismatches=0`, checkpoint `a433b491…`, binding `2238a7d6…`; trace + manifest + table + shards; reduction `match=true`; SID-chain `PASS` | **PASS** |
| C5 | Stage4 `PASS`, `archive_ready`, `issues=[]`; R2 archive + ledger | `audit_20261207T061201Z.json`: `PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive + ledger | **PASS** |
| C6 | comparison on 24,772 rows with paired deltas, first-loss, conditionals, independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`: hits **2,234**, R@10 **0.09018246**, NDCG@10 **0.06700648**; paired vs all 12 references; first-loss `12,956/7,431/1,427/724`; `L2|L1 0.37111`, `L3|L2 0.67457` | **PASS** |

## Result

**Negative against the frozen gate by the strict comparison.** `2,234 ≤ 2,234.33` (the gate is the
three-run mean; the strict rule is `>`), so this is a FAIL of **0.33 hits** — one third of a single
hit. Context from the same run: +69 over v15 (#806, 2,165), +43 over v14 (#803, 2,191), +48 over v13
(#800, 2,186), +130 over seed A, −32 below v9's own run (#772, 2,266), −138 below seed C.

The mechanism did what #808 designed: the graphrecip field is the v9 field to Pearson 0.9999 /
Procrustes 0.0075, and the recall jumped 69 hits from v15. The remaining gap is no longer the kernel —
it is Stage2/Stage3 run variance at a v9-equivalent target (the same phenomenon seen between
#795/#797). Under §19g there is no rerun, no seed change and no tuning: the frozen single run is the
verdict. The #719 gate is formally unmet; the graphffl (5/5) stage is not authorised by this issue.
