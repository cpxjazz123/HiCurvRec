# Issue #788 verdict — K_geo v11 graphm4 full run (Stage2/3/4), gate PASS

**INFRA_MODE = FROZEN.** Locked implementation `db35fd1b89`; no mechanism, `model/*.py`, target or
protocol change. Infra snapshot start vs end: all ten protected components unchanged.

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree equals `db35fd1b89`, `model/*.py` zero diff, target `c56094b4…` | `git diff db35fd1b89 HEAD -- <tree/target>` empty; trainer hash-checks the sidecar binding; model byte-identical | `infra_snapshot_*.json`, #787 `PROVENANCE.json`, generation logs | PASS |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel drift | run `stage2_252a87…`, exit 0, `world_size=4`, `per-rank=1024`, `global=4096`, `last_epoch=1000`, `source_digest=3b8010cd…`; SID `eb334168…`; collision `0.974904/0.346100/0.035376`; occupancy `249/256/256`; `l1_hard_er 11.811661`; P/N `0.073753/0.006244`; kernel drift `0.0` | `stage2_metrics.json` sha256 `2be2e290…`, canonical record, run logs | PASS |
| C3 | `sid_quality` exact values | `allow=true`, collision `0.0354 < 0.40`; quant `0.086`, rank `7.92`, **no warnings** | `C3_SID_QUALITY.json` | PASS |
| C4 | clean MCP 4-card DDP, 150 epochs, beam 20, same-run trace; binding/checkpoint hashes; predictions/trace/manifest/table/meta; `rank_mismatches=0` | generation `Dec-07-2026_12-03-58`; `stage3_checkpoint_sha256 3f9b321d…`; `archive_binding_sha256 89650e39…`; all artefacts present; `rank_mismatches=0` | `test_final.json`, `decode_trace.npz`, manifest, table, `predictions/` | PASS |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 | PASS / true / `[]`; R2 `r2:genrec/409/` (52 files, ledger key `409`) | `results/research/stage4/audits/audit_20261207T011316Z.json`; `R2_UPLOAD.log`; ledger | PASS |
| C6 | comparison on the same 24,772 rows plus independent recomputation | 2,340 hits, `R@10 0.09446148877765219`, `NDCG@10 0.0705650056`; paired deltas and layer diagnostics in `REPORT.md`; independent reduction reproduces all four metrics exactly; SID-chain check PASS | `STAGE3_ANALYSIS.json`, `REPLAY_REDUCTION.json`, `SID_CHAIN_CHECK.json`, `replay/` | PASS |

## Result

| metric | value |
|---|---:|
| hits@10 | **2,340 / 24,772** |
| Recall@10 | **0.09446148877765219** |
| gate (`#495` graphm4 baseline) | 2,306 |
| delta | **+34 hits (+0.137 pp) → PASS** |
| vs stage-1 `#663` | −64 |
| vs v5 `#754` | −28 |
| vs `#740` | −24 |
| vs `curvdiff` | +27 |
| vs base_rq / R2 163 / R2 123 | +247 / −210 / −226 |

Layers: first loss L1/L2/L3/full `11,967/8,596/1,116/753`; `L2|L1 0.3287` (baseline 0.3410),
`L3|L2 0.7349` (baseline 0.7059, v5 0.7162) — the m4 field wins at the L3 code and loses a little
at L2.

## Knowledge increment

- The v11 mechanism ports to a second motif and clears its gate (+34 over the #495 baseline, +27
  over the calibrated-curvature arm) with no refit; the three m4 experts remain 24–64 hits ahead,
  a much smaller gap than the wedge arm faced.
- Because the m4 calibration gain is four times smaller, the field is mild (`mean 0.946`) and the
  improvement lands at L3 rather than L1 — the layer signature follows the calibration, not the
  shared constants.
- The 2/5 migration is confirmed as a mechanism-transfer success; `graphm3` (3/5) preparation is
  now authorised by the issue's next-step clause.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (locked tree, no stub).
2. Necessary checks executed — **yes**: admission smoke, SID gate, Stage3 protocol gate, Stage4
   PASS, replay/reduction.
3. Required training — **yes**: Stage2 1000/1000, Stage3 150/150, same-run trace.
4. Infra boundary — **yes**: start/end snapshots identical.
5. Remaining executable task — **none**.

Result: **COMPLETED, gate PASS**.
