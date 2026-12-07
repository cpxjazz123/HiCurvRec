# Issue #795 verdict — K_geo v12 graphm3 full run (Stage2/3/4), negative against the gate

**INFRA_MODE = FROZEN.** Locked implementation `5a0b67b0a4`; no mechanism, `model/*.py`, target or
protocol change. Infra snapshot start vs end identical.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree equals `5a0b67b0a4`, `model/*.py` zero diff, target `7a56959f…` | `git diff 5a0b67b0a4 HEAD -- <tree/target>` empty; trainer hash-checks the sidecar binding; model byte-identical | `infra_snapshot_*.json`, #794 `PROVENANCE.json` | PASS |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel drift | run `stage2_9a3b86…`, exit 0, `world_size=4`, `per-rank=1024`, `global=4096`, `last_epoch=1000`, `source_digest=acc903c4…`; SID `112c2a09…`; collision `0.976315/0.445575/0.072768`; occupancy `235/256/256`; `l1_hard_er 12.926623`; P/N `0.099225/0.007676`; kernel drift `0.0`, `asymmetry 0` | `stage2_metrics.json` sha256 `41f7d508…`, canonical record, run logs | PASS |
| C3 | `sid_quality` exact values | `allow=true`, collision `0.0728 < 0.40`; quant `0.061`, rank `4.11`, no warnings | `C3_SID_QUALITY.json` | PASS |
| C4 | clean MCP 4-card DDP, 150 epochs, beam 20, same-run trace; hashes/artefacts; `rank_mismatches=0` | generation `Dec-07-2026_13-30-29`; `stage3_checkpoint_sha256 fe80c933…`; `archive_binding_sha256 c8a57b84…`; all artefacts present; `rank_mismatches=0` | `test_final.json`, trace, manifest, table, `predictions/` | PASS |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 | PASS / true / `[]`; R2 `r2:genrec/411/` (52 files, ledger key `411`) | `results/research/stage4/audits/audit_20261207T024002Z.json`; `R2_UPLOAD.log`; ledger | PASS |
| C6 | comparison on the same rows plus independent recomputation | 2,187 hits, `R@10 0.0882851607`, `NDCG@10 0.0667132846`; paired deltas and layer diagnostics in `REPORT.md`; independent reduction exact; SID-chain check PASS | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`, `replay/` | PASS |

## Result

| metric | value |
|---|---:|
| hits@10 | **2,187 / 24,772** |
| Recall@10 | **0.08828516066526723** |
| gate (`#653` mean) | 2,301.33 |
| delta | **−114.33 hits (−0.4616 pp) → FAIL** |
| vs seed A / B / C | −180 / −50 / −113 |
| vs `stage1_579` / `v7_763` / `v11_792` / `v5_756` | −179 / −190 / −110 / −109 |
| vs base_rq / R2 163 / R2 123 | +94 / −363 / −379 |

Layers: first loss L1/L2/L3/full `11,801/8,812/1,185/787`; `L2|L1 0.3206` (weakest in the
comparison), `L3|L2 0.7151`; SID L3 collision `0.072768`; `l1_hard_er 12.9266`.

## Key observation: identical target, different run

The v12 target's content digest `a0955d49…` is identical to the v7 target's; the v7 and v12
trainer constants match (no protocol difference found). v7's generation scored 2,377 on that
target, this run 2,187 — a 190-hit spread from the same recipe. Under §19g a second seed is not
allowed, so this is the single-seed outcome; the spread is larger than the gate distance and
makes the #792 and #795 measurements statistically indistinguishable under the current policy.

## Knowledge increment

- The kernel design met its stated goals (v7/wedge fidelity to machine precision, continuous
  regime weight, exact zero-curvature degeneracy), but the recall outcome is dominated by Stage2
  run variance on graphm3, not by the target.
- The `L2|L1 0.3206` is the weakest conditional in the comparison; if any mechanism signal exists
  in this run, it is at the L2 step, not at the far-edge field.
- The one-run-per-mechanism rule cannot distinguish v12, v11 and the gate on graphm3; a
  conclusion requires either an authorised recipe change or a different motif, not a re-run.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (locked tree, no stub).
2. Necessary checks executed — **yes**: admission smoke, SID gate, Stage3 protocol gate, Stage4
   PASS, replay/reduction.
3. Required training — **yes**: Stage2 1000/1000, Stage3 150/150, same-run trace.
4. Infra boundary — **yes**: start/end snapshots identical.
5. Remaining executable task — **none**; the gate miss is a scientific result.

Result: **COMPLETED (negative against the 2,301.33 gate)**. No tuning, no second seed, no
ablation; the 4/5 `graphrecip` stage is not authorised by this issue.
