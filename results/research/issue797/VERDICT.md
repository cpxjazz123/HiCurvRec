# Issue #797 verdict — K_geo v13 graphm3 full run: **PASS** (2,344 vs gate 2,301.33)

**INFRA_MODE = FROZEN.** Implemented at locked `dccc6ffd58`; tree diff 0 files, `model/*.py` zero diff,
frozen target sha `d9ae3212…` matches the sidecar. No tuning, no second seed, no ablation;
Stage2/3 only through `stage2_start`/`stage3_start`.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | tree == `dccc6ffd58`, `model/*.py` zero diff, target sha == sidecar | zero-file diff; sha256 identical; 4/4 model files byte-equal | **PASS** |
| C2 | Stage2 full: 4-rank logs, SID SHA, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit drift 0.0 | `stage2_metrics.json/.log`; run `stage2_0e4e2b77…`, exit 0, 1000/1000 epochs, global 4096, SID `413609db…`, collisions `0.975912 / 0.437714 / 0.079319`, occupancy `[239,256,256]`, `l1_hard_er 13.17249`, P/N `0.089738 / 0.006813`, drift **0.0** | **PASS** |
| C3 | SID gate `allow` with exact numbers | `C3_SID_QUALITY.json`: `allow=true`, collision `0.0793187 < 0.40`, quant error `0.0591661`, effective rank `4.04618` | **PASS** |
| C4 | clean 4-rank Stage3, same-run trace, bindings, `rank_mismatches=0` | generation `Dec-07-2026_14-15-35`: 150/150, beam 20, `rank_mismatches=0`, checkpoint `f0bd6c5a…`, binding `baa1ce71…`, SID `413609db…`; trace + manifest + table + 4 shards present; independent reduction `match=true`; SID-chain cross-check `PASS` | **PASS** |
| C5 | Stage4 `PASS`, `archive_ready`, `issues=[]`; R2 archive + ledger | `audit_20261207T032622Z.json`: `PASS`, `archive_ready=true`, `issues=[]`; R2 six-piece archive logged in `R2_UPLOAD.log`, ledger entry appended | **PASS** |
| C6 | comparison on 24,772 rows with paired deltas, first-loss, conditionals, independent reduction | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`: hits **2,344**, R@10 **0.09462296**, NDCG@10 **0.07090288**; paired vs all 11 references; first-loss `12,305/8,279/979/865`; `L2|L1 0.33593`, `L3|L2 0.76624` | **PASS** |

## Result

**Positive against the frozen gate.** `2,344 > 2,301.33` (+42.67); R@10 `0.09462 > 0.065` (§25).
Against the predecessor that shares this target's lineage: v12 `2,187` → **+157** (gain 459 / loss 302);
v11 `2,297` → +47; v5 `2,296` → +48. It trails v7 `2,377` (−33) and baseline seed A `2,367` (−23) but
leads the three-seed mean. Conditional `L2|L1` rose from v12's `0.32064` to `0.33593`, the exact weakness
the #796 diagnosis targeted; the fresh Stage2 SID (`413609db…`, L3 collision 0.0793) supplies the new
target sensitivity.

Per §19g this single run is the verdict: no rerun, no seed change, no tuning. The graphm3 K_geo line now
has a positive gate result at the v13 mechanism; the next step belongs to the owner's 4/5 graphrecip
authorisation, not to this issue.
