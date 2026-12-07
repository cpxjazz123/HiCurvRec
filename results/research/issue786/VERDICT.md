# Issue #786 verdict — K_geo v11 full run (Stage2/3/4), gate PASS

**INFRA_MODE = FROZEN.** Locked implementation `3d3c8341b6`; no mechanism, `model/*.py`, target or
protocol change. Infra snapshot start vs end: all ten protected components unchanged
(`infra_snapshot_{start,end}.json`).

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | tree equals `3d3c8341b6`, `model/*.py` zero diff, target `ecb222c6…` | `git diff 3d3c8341b6 HEAD -- <tree/target>` empty; snapshot `src/` hash-checked by the trainer against the sidecar; model files byte-identical | `infra_snapshot_*.json`, `PROVENANCE.json` (#785), generation logs | PASS |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, collisions, occupancy, P/N/C, `l1_hard_er`, kernel drift | run `stage2_95c70f…`, exit 0, `world_size=4`, `batch_size_per_rank=1024`, `global_batch_size=4096`, `last_epoch=1000`, `source_digest=92149ac9…`; SID `09e79a2d…`; collision `0.975307/0.359303/0.038198`; occupancy `245/256/256`; `l1_hard_er 18.760354`; P/N `0.112950/0.006021`; kernel drift `0.0` | `stage2_metrics.json` sha256 `b342569e…`, canonical record, run logs | PASS |
| C3 | `sid_quality` gate with exact values | `allow=true`, collision `0.0382 < 0.40`; quant `0.128`, rank `11.65` warnings only | `C3_SID_QUALITY.json` sha256 `10b88eb7…` | PASS |
| C4 | clean MCP 4-card DDP 150 epochs beam 20 same-run trace; binding/checkpoint hashes; predictions/trace/manifest/table/meta; `rank_mismatches=0` | generation `Dec-07-2026_11-22-41`; protocol gate verified; `stage3_checkpoint_sha256 6ac43b8c…`; `archive_binding_sha256 346b53d0…`; all artefacts present; `rank_mismatches=0` | `test_final.json` sha256 `c6e89763…`; trace `046c0f8a…`; manifest `b22da36b…`; table `61e0c29b…` | PASS |
| C5 | Stage4 `PASS`, `archive_ready=true`, `issues=[]`, R2 archive | PASS / true / `[]`; R2 `r2:genrec/408/` (52 files, ledger key `408`) | `results/research/stage4/audits/audit_20261207T003259Z.json` sha256 `95077adc…`; `R2_UPLOAD.log`; ledger | PASS |
| C6 | comparison on the same 24,772 rows plus independent recomputation | 2,569 hits, `R@10 0.10370579686743098`, `NDCG@10 0.0762816662`; paired deltas and layer diagnostics in `REPORT.md`; independent reduction reproduces all four metrics exactly; SID-chain check PASS | `STAGE3_ANALYSIS.json` sha256 `20b2b417…`; `REPLAY_REDUCTION.json` sha256 `12610536…`; `SID_CHAIN_CHECK.json` | PASS |

## Result

| metric | value |
|---|---:|
| hits@10 | **2,569 / 24,772** |
| Recall@10 | **0.10370579686743098** |
| gate (`#501`) | 2,451 |
| delta | **+118 hits (+0.476 pp) → PASS** |
| vs v5 `#751` | +28 |
| vs v10 `#784` | +141 |
| vs v9 `#778` | +154 |
| vs `#647` / `#579` / `#604` | −9 / −41 / −42 |

- Layers: first loss L1/L2/L3/full `12,191/7,742/1,488/782`; `L2|L1 0.3846` (best in the family),
  `L3|L2 0.6925` (below v10 `0.7142`, v5 `0.7187`).
- Independent recomputation: `tools/iteration/analysis.reduce_predictions` reproduces every
  headline number exactly (`REPLAY_REDUCTION.json`); the analyzer `sid_chain` equals the §63
  record on distinct L3 triples, distinct L2, collision `0.038198`, refinement `0.891076`
  (`SID_CHAIN_CHECK.json`). `tools/iteration/replay.py::write` output kept under `replay/`; its
  independent-reduction and artefact checks PASS, and its four `sid_chain` rows log
  `expected=None` for the same flat-schema reason documented in #784.

## Knowledge increment

- H12 confirmed end to end: the affine v5-faithful target (Procrustes `0.0634`) converts into
  recall, `+141` over v10 and `+28` over the v5 lookup kernel, clearing the gate by `+118`.
- H11 sharpened: v11 has the best `L2|L1` in the family (`0.3846`) and the weakest `L3|L2`
  (`0.6925`); the remaining `41–42` hit gap to `#579`/`#604` and `9` to `#647` is in the
  second→third code step, not in far-edge damping.
- The `enhanced_share 5.65%` deviation recorded in #785 did not matter; target-coordinate
  fidelity was the right criterion.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (locked tree, no stub).
2. Necessary checks executed — **yes**: Stage2 admission smoke, SID gate, Stage3 protocol gate,
   Stage4 PASS, replay/reduction.
3. Required training — **yes**: Stage2 1000/1000, Stage3 150/150, same-run trace.
4. Infra boundary — **yes**: start/end snapshots identical; no protocol or mechanism edit.
5. Remaining executable task — **none**.

Result: **COMPLETED, gate PASS**. Per the issue's next-step clause the `graphm4` `K_geo v11`
migration preparation is now authorised; no tuning was applied because none was needed.
