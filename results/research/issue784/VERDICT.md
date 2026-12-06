# Issue #784 verdict — K_geo v10 full run (Stage2/3/4), negative result against the gate

**INFRA_MODE = FROZEN.** Locked implementation `f94338f89a`; no mechanism, `model/*.py` or
protocol change. Infra snapshot start vs end: all ten protected components unchanged
(`infra_snapshot_start.json`, `infra_snapshot_end.json`, HEAD `8ad1950ac5`).

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | run the audited tree at `f94338f89a`; kernel/`model/*.py` unchanged; frozen target `9909529d…` registered | `git diff f94338f89a HEAD -- <tree>` empty; run snapshot sources byte-identical to the tree for `model/*.py`, `geokernel_v10_wedge.py`, `graphcoord.py`, `zero_diag.py`, `curvdiff_mixed.py`; `target_identity.json` binds `9909529d…` / digest `4b8c1b35…`, current npz hash matches | `infra_snapshot_*.json`, snapshot `src/` check, `target_identity.json` | PASS |
| C2 | Stage2 4-rank/1024/1/4096, 1000 epochs, seed 42; four rank logs; SID SHA, L1/L2/L3 collision, occupancy, P/N/C, `l1_hard_er` non-null, kernel audit | run `stage2_f19e67…`, exit 0, `world_size=4`, `batch_size_per_rank=1024`, `global_batch_size=4096`, `last_epoch=1000`; SID `488b4ece…`; collision `0.975408/0.348115/0.037291`; occupancy `244/256/256`; `l1_hard_er 18.889044`; P/N `0.107944/0.005715`; kernel audit drift `0.0` | `stage2_metrics.json` (sha256 `920ecdc2…`), canonical `stage2_metrics/488b4ece….json`, run logs | PASS |
| C3 | admission gate `allow=true` with exact values | collision `0.0373 < 0.40`, `allow=true`; quant `0.127`/rank `11.42` warnings only (§89) | `C3_SID_QUALITY.json` sha256 `4e40e3e4…` | PASS |
| C4 | clean MCP 4-card DDP `per-rank=1024/global=4096`, 150 epochs, beam 20, same-run trace; `test_final.json` with `archive_binding`/`archive_binding_sha256`/`stage3_checkpoint_sha256`; predictions/trace/manifest/table/meta; `rank_mismatches=0` | generation `Dec-07-2026_10-31-26`; protocol gate verified 150/NO_EVAL/SKIP_TEST=False/42/beam 20; `stage3_checkpoint_sha256 8631206d…`; `archive_binding_sha256 60b984e1…`; `decode_trace.npz` + manifest + table + `predictions/` present; `rank_mismatches=0` | `test_final.json` sha256 `3be4f6d5…`; trace `524ee1af…`; manifest `0b396d08…`; table `b67b1efb…` | PASS |
| C5 | Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`; R2 archive | Stage4 PASS, archive_ready true, issues `[]`; R2 upload | `results/research/stage4/audits/audit_20261206T234204Z.json`; `R2_UPLOAD.log` | PASS |
| C6 | comparison report on the same 24,772 rows | 2,428 hits, all paired deltas and layer diagnostics in `REPORT.md`/`STAGE3_ANALYSIS.json`; independent reduction reproduces `0.09801388664621347` exactly | `STAGE3_ANALYSIS.json` sha256 `294a9e90…`; `REPLAY_REDUCTION.json` sha256 `9a627d03…` | PASS |

## Result (scientific)

| metric | value |
|---|---:|
| hits@10 | **2,428 / 24,772** |
| Recall@10 | **0.09801388664621347** |
| gate (`#501`) | 2,451 |
| delta | **−23 hits (−0.093 pp) → FAIL** |
| vs v9 `#778` | +13 |
| vs v5 `#751` | −113 |

- Layer split: first loss L1/L2/L3/full `12,548/7,753/1,278/765`; `L2|L1 0.3658` (v9 0.3493,
  v5 0.3728), `L3|L2 0.7142` (v9 0.7563, v5 0.7187).
- Independent recomputation: `tools/iteration/replay_reduction.py` (reuses
  `analysis.reduce_predictions`) reproduces every headline number exactly; the SID chain check
  (`SID_CHAIN_CHECK.json`) matches the §63 record field by field.
- `tools/iteration/replay.py::write` was also executed; its independent-reduction and artefact
  checks PASS, while its four `sid_chain` rows report `expected=None` because the §63 canonical
  record carries the flat catalogue fields rather than the nested `catalogue` block the replay
  writer looks up. `SID_CHAIN_CHECK.json` closes that gap explicitly; the canonical record was not
  rewritten (history is immutable, §63).

## Knowledge increment (no tuning applied)

1. Reproducing v5's kernel field much more closely (v10 vs v5 Pearson `0.9878`, v9 vs v5 `0.0016`)
   recovers only 13 of the 126 hits v9 lost: the joint `D_full` term plus the asymmetric dynamic
   range explain a small part of v5's advantage, not all of it. The remaining 113-hit gap is
   either kernel-tail shape (65.9% of edges still differ by >10%, Procrustes residual `0.385`) or
   single-seed variation, which §19g forbids measuring.
2. v10 improves `L2|L1` over v9 but degrades `L3|L2` (1,278 vs 1,033 L3 first-losses). The far-edge
   damping that motivated v10 is no longer the dominant deficit; the next iteration must target
   the L2→L3 transition.
3. Hypothesis update: H10 (v5's advantage is explained by far-edge suppression + damping floor) is
   **REFUTED** as a sufficient explanation: v10 restores both and still trails v5 by 113 hits.
   H11 (training-time kernel effect on L1→L2 is real but the L2→L3 quantisation is the bottleneck)
   is **SUPPORTED** by the layer table.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (locked tree, no stub).
2. Necessary tests/checks executed — **yes**: Stage2 admission smoke, SID gate, Stage3 protocol
   gate, Stage4 PASS, replay/reduction.
3. Required training completed — **yes**: Stage2 1000/1000, Stage3 150/150, same-run trace.
4. Infra boundary — **yes**: start/end snapshots identical; no protocol or mechanism edit.
5. Remaining executable task — **none** for the six acceptance items; the gate failure is a
   scientific result, not a missing step.

Result: **COMPLETED (negative against the 2,451 gate)**. No tuning, no second seed, no ablation.
Because the gate was not cleared, the `graphm4` `K_geo v10` migration is **not** authorised by
this issue's own next-step clause.
