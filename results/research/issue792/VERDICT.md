# Issue #792 verdict — K_geo v11 graphm3 full run (Stage2/3/4), negative against the gate

**INFRA_MODE = FROZEN.** Locked implementation `0c2b3655c9`; no mechanism, `model/*.py`, target or
protocol change. Infra snapshot start vs end identical.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree equals `0c2b3655c9`, `model/*.py` zero diff, target `dbb89d94…` | `git diff 0c2b3655c9 HEAD -- <tree/target>` empty; trainer hash-checks the sidecar binding; model byte-identical | `infra_snapshot_*.json`, #791 `PROVENANCE.json` | PASS |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel drift | run `stage2_52625d…`, exit 0, `world_size=4`, `per-rank=1024`, `global=4096`, `last_epoch=1000`, `source_digest=e2c62484…`; SID `81ae1435…`; collision `0.976214/0.434086/0.072667`; occupancy `236/256/256`; `l1_hard_er 16.174541`; P/N `0.115897/0.007165`; kernel drift `0.0` | `stage2_metrics.json` sha256 `7e49138f…`, canonical record, run logs | PASS |
| C3 | `sid_quality` exact values | `allow=true`, collision `0.0727 < 0.40`; quant `0.061`, rank `4.20`, no warnings | `C3_SID_QUALITY.json` | PASS |
| C4 | clean MCP 4-card DDP, 150 epochs, beam 20, same-run trace; hashes/artefacts; `rank_mismatches=0` | generation `Dec-07-2026_12-38-36`; `stage3_checkpoint_sha256 fcdccd9a…`; `archive_binding_sha256 5f13f34b…`; all artefacts present; `rank_mismatches=0` | `test_final.json`, trace, manifest, table, `predictions/` | PASS |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 | PASS / true / `[]`; R2 `r2:genrec/410/` (52 files, ledger key `410`) | `results/research/stage4/audits/audit_20261207T014831Z.json`; `R2_UPLOAD.log`; ledger | PASS |
| C6 | comparison on the same 24,772 rows plus independent recomputation | 2,297 hits, `R@10 0.09272565800096884`, `NDCG@10 0.0686129664`; paired deltas and layer diagnostics in `REPORT.md`; independent reduction exact; SID-chain check PASS | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`, `replay/` | PASS |

## Result

| metric | value |
|---|---:|
| hits@10 | **2,297 / 24,772** |
| Recall@10 | **0.09272565800096884** |
| gate (`#653` mean) | 2,301.33 |
| delta | **−4.33 hits (−0.0175 pp) → FAIL** |
| vs seed A / B / C | −70 / +60 / −3 |
| vs `stage1_579` / `v7_763` / `v5_756` | −69 / −80 / +1 |
| vs base_rq / R2 163 / R2 123 | +204 / −253 / −269 |

Layers: first loss L1/L2/L3/full `12,033/8,344/1,249/849`; `L2|L1 0.3450`,
`L3|L2 0.7158` (v5 0.6972, v7 0.7342); SID L3 collision `0.072667`; `l1_hard_er 16.1745`.

## Knowledge increment

- The v11 mechanism is not recall-positive on the triangle motif: `−4.33` against the #653 seed
  mean and `−69/−80` against the stage-1/v7 arms. The candidate sits inside the seed spread
  (`−70 … +60`), but §19g forbids a second seed, so the measured result stands.
- The m3 layer signature is mixed: L3 improves over v5 while the full-SID stage costs 849 rows;
  the failure is not a single-layer collapse.
- Together with #786 (`+118` wedge) and #788 (`+34` m4), the transfer is motif-dependent. A better
  target coordinate is not sufficient on m3; the next iteration must diagnose the triangle-motif
  interaction with the quantiser instead of re-tuning kernel constants.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (locked tree, no stub).
2. Necessary checks executed — **yes**: admission smoke, SID gate, Stage3 protocol gate, Stage4
   PASS, replay/reduction.
3. Required training — **yes**: Stage2 1000/1000, Stage3 150/150, same-run trace.
4. Infra boundary — **yes**: start/end snapshots identical.
5. Remaining executable task — **none**; the gate miss is a scientific result, not a missing step.

Result: **COMPLETED (negative against the 2,301.33 gate)**. No tuning, no second seed, no
ablation; the 4/5 `graphrecip` stage is not authorised by this issue.
