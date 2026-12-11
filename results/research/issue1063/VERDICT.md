# Issue #1063 — final verdict

## Headline

**NEGATIVE.** v26 full hits@10 = **2,072** vs Phase 1 **2,136** (-64), although
L1 survived **12,290** vs **11,604** (+686) and L2 **4,235** vs **3,732** (+503).
L3 survived is 2,729 vs 2,788 (-59); `L3|L2` is 0.6444 vs 0.7471.

The issue's positive criterion requires full hits > 2,136 and L1 recovery; the
L1 condition is met but the full-hit condition is not, so the verdict is NEGATIVE.
Negative branch executed: no other motif, Stage4, R2, replay, second seed, or
repeated run.

## Layer diagnosis

| layer | Phase 1 | v25 | v26 |
|---|---:|---:|---:|
| L1 | 11,604 | 10,309 | 12,290 |
| L2 | 3,732 | 3,325 | 4,235 |
| L3 | 2,788 | 2,543 | 2,729 |
| full | 2,136 | 2,028 | 2,072 |
| L2\|L1 | .32161 | .32253 | .34459 |
| L3\|L2 | .74705 | .76481 | .64439 |

The L1-cost mechanism worked, but it shifted the bottleneck to L3: more L1/L2
survivors are not converted into full SIDs. The next implementation should keep
the L1 gain and restore L3 conditional retention.

## Acceptance

| id | requirement | evidence | status |
|---|---|---|---|
| C1 | v26 tree only; model 4/4 | `TREE_MANIFEST` from #1062 + evidence | PASS |
| C2 | Stage2 single card, 1024×4=4096, 1000 epochs, seed 42 | `STAGE2_EVIDENCE.json`; native log | PASS |
| C3 | SID SHA, collision, occupancy, P/N/C, L1 bias, local/long | `STAGE2_EVIDENCE.json` | PASS |
| C4 | Stage3 single card 1024, 150 epochs, seed 42, beam 20, same run | `STAGE3_EVIDENCE.json`; trace manifest | PASS |
| C5 | test_final L1/L2/L3/full, conditional hits | `STAGE3_EVIDENCE.json`; `LAYER_DIAGNOSIS.md` | PASS |
| C6 | compare 2,136; negative stop and layer diagnosis | this file | PASS (NEGATIVE) |
| C7 | no Stage4/R2/replay/second seed/other motifs | run log | PASS |
| C8 | evidence under `results/research/issue1063/` | this directory | PASS |

## Infrastructure recovery (disclosed)

- Two pre-formal Stage2 dispatches failed on L1 wrapper batch-id wiring
  (`init_codebook` and periodic eval); fixed before the completed run.
- The completed checkpoint carried wrapper buffers not understood by the frozen
  export check; a tree-side load adapter reconstructs the deterministic context
  and reproduces the trainer SID exactly (`same_l1=1.0`, `same_l3=1.0`).
- The completed result was rebound to a source snapshot containing that adapter
  (`stage2_rebind_62574305873c`); weights/SID unchanged, no retraining.
- Stage3 warm daemon was stale; socket/process were reset before the run.
No public runtime, asset, model or frozen target was modified.

## Closure answers

1. Production code implemented? Yes (v26 tree; wiring/export adapter fixed).
2. Necessary tests executed? Yes: candidate 76 passed; Stage2/3 protocol checks;
   export check 100% agreement; trace merge.
3. Required training completed? Yes: one completed Stage2 1000-epoch run and one
   Stage3 150-epoch run.
4. Infra boundary respected? FROZEN; only existing rebind/state recovery and
   tree-side export adapter, disclosed.
5. Remaining executable task? No run is authorized by the negative branch.
