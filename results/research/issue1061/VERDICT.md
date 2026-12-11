# Issue #1061 — final verdict

## Headline

**NEGATIVE.** v25 full hits@10 = **2,028** vs Phase 1 **2,136** (-108) and
v24 **1,953** (+75). L1 survived = **10,309** vs Phase 1 **11,604** (-1,295)
and v24 **9,957** (+352). The issue requires full > 2,136 and L1 recovery
toward/above 11,604; neither is met.

## Layer diagnosis

| layer | Phase 1 | v24 | v25 |
|---|---:|---:|---:|
| L1 | 11,604 | 9,957 | 10,309 |
| L2 | 3,732 | 3,229 | 3,325 |
| L3 | 2,788 | 2,515 | 2,543 |
| full | 2,136 | 1,953 | 2,028 |
| L2\|L1 | .32161 | .32429 | .32253 |
| L3\|L2 | .74705 | .77888 | .76481 |

Local-edge preservation recovers 21.4% of v24's L1 deficit, but the target
family still replaces the Phase 1 target support (99.70% L1-prefix change vs
Phase 1; 53.50% vs v24). The remaining L1 loss cannot be attributed solely to
the long-range kernel. The negative branch is triggered; no further run.

## Acceptance

| id | requirement | evidence | status |
|---|---|---|---|
| C1 | recip pilot only; locked v25 tree | `TREE_MANIFEST`; only import/alias wiring corrected; model 4/4 | PASS |
| C2 | single card, 1024×4=4096, 1000 epochs, seed 42 | `STAGE2_EVIDENCE.json`; logs; metrics epoch 1000 | PASS (receipt `world_size` field defect recorded) |
| C3 | Stage3 single card 1024, 150 epochs, seed 42, beam 20, same run | `STAGE3_EVIDENCE.json`; trace manifest; merge receipt | PASS |
| C4 | SID SHA, 3-level collision, occupancy, P/N/C, edge distribution | `STAGE2_EVIDENCE.json`; `stage2_metrics/3b106...json` | PASS |
| C5 | test_final L1/L2/L3/full, conditional hits, collision/occupancy | `STAGE3_EVIDENCE.json`; `LAYER_DIAGNOSIS.md` | PASS |
| C6 | compare 2,136; negative stop and layer diagnosis | this file; `LAYER_DIAGNOSIS.md` | PASS (NEGATIVE) |
| C7 | no Stage4/R2/replay/second seed/other motifs | no such runs | PASS |
| C8 | no model/frozen-target/runtime edits | model 4/4; target frozen; only wiring fixes | PASS |
| C9 | evidence under `results/research/issue1061/` | this directory | PASS |

## Infrastructure recovery (disclosed)

- Stage2 worker state race: failed attempt 2 overwrote the successful attempt 3
  state; restored with existing `save_state` from `load_run` values.
- Stale Stage3 warm daemon: stopped the old v24 daemon and restarted the parent
  before any trainer process; the fresh daemon then launched the trainer.
- Stage2 completion receipt `world_size=4` mismatch: reported, not used as
  protocol evidence; native log/metrics say 1.
No public runtime source, model, or frozen target was modified.

## Closure answers

1. Production code implemented? Yes (v25 tree; only import/alias wiring fixed).
2. Necessary tests executed? Yes: candidate 82 passed before dispatch; Stage2/3
   protocol checks; trace merge.
3. Required training completed? Yes: one Stage2 1000-epoch run and one Stage3
   150-epoch run.
4. Infra boundary respected? FROZEN; only runtime state recovery and stale daemon
   restart, both disclosed.
5. Remaining executable task? No run is authorized by the negative branch.
