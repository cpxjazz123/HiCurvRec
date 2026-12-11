# Issue #1059 — final verdict

## Headline

| metric | Phase 1 recip baseline | v24 recip pilot | delta |
|---|---:|---:|---:|
| Stage3 hits@10 | **2,136** | **1,953** | **-183** |
| Stage3 R@10 | 0.0862264 | 0.0788390 | -0.0073874 |
| R@5 | 0.0721783 | 0.0656790 | -0.0064993 |
| NDCG@10 | 0.0668476 | 0.0603912 | -0.0064564 |

**Verdict: NEGATIVE.** The v24 pure-manifold edge-weight pilot does not improve
recip; the issue's first-negative stop rule is triggered. No Stage4, R2, replay,
second seed, or other motif was run.

## Layer diagnosis (raw traces, 24,772 evaluation rows)

| layer | Phase 1 | v24 | delta |
|---|---:|---:|---:|
| L1 survived | 11,604 | 9,957 | **-1,647** |
| L2 survived | 3,732 | 3,229 | **-503** |
| L3 survived | 2,788 | 2,515 | **-273** |
| full SID hit@10 | 2,136 | 1,953 | **-183** |
| L1 first loss | 13,168 | 14,815 | +1,647 |
| L2 first loss | 21,040 | 21,543 | +503 |
| L3 first loss | 21,984 | 22,257 | +273 |
| L2 given L1 | 0.3216 | 0.3243 | +0.0027 |
| L3 given L2 | 0.7471 | 0.7789 | +0.0318 |

The failure starts at **L1**: v24 loses 1,647 L1 survivors. Later conditional
retention is slightly better (`L2|L1` +0.0027, `L3|L2` +0.0318), so the full-SID
deficit (-183) is much smaller than the L1 deficit; the edge transform perturbs
the coarse assignment more than the refinement layers. The next mechanism must
target L1 coverage/assignment, not another global edge-weight multiplier.

## Acceptance

| id | requirement | evidence | status |
|---|---|---|---|
| C1 | recip pilot only, locked tree | `TREE_MANIFEST`; tree diff only import/alias corrections | PASS |
| C2 | Stage2 single card, 1024×4, 1000 epochs, seed 42 | `STAGE2_EVIDENCE.json`; metrics epoch 1000 | PASS |
| C3 | 2×10 and 2×520 probes pass | `determinism/phase10_pass`, `phase520_pass` | PASS |
| C4 | SID hash/collision/occupancy/P-N-C/edge distribution | `STAGE2_EVIDENCE.json`, `stage2_metrics/699...json` | PASS |
| C5 | Stage3 single card, 1024, 150 epochs, seed 42, beam 20, same run | `STAGE3_EVIDENCE.json`; trace manifest | PASS |
| C6 | final metrics and layer hits | `STAGE3_EVIDENCE.json`; computed from `decode_trace.npz` | PASS |
| C7 | compare 2,136; negative stop + layer diagnosis | this file; `LAYER_DIAGNOSIS.md` | PASS (NEGATIVE) |
| C8 | no Stage4/R2/multi-seed/replay/other motifs; model/frozen unchanged | no such runs; model diff empty | PASS with infrastructure recovery exception |
| C9 | evidence under issue1059 | this directory | PASS |

## Infrastructure recovery (disclosed, not hidden)

The post-refactor runtime was broken before dispatch: the Stage2 worker could
not import `tools`, the warm daemon path still pointed at `tools/research/stage2`,
the completion helper was excluded from the wildcard import, `export_check`
resolved the repository one directory too high, and `anticollapse` was missing.
These were repaired only as required to execute the already-authorized run; no
model or frozen target was changed. The checkpoint was rebound with the existing
launcher helper, and the export gate was rerun against the actual checkpoint.
The Stage2 completion receipt was not produced by the broken worker; the
1000-epoch metrics and three artifacts are authoritative and are preserved.

## Mandatory closure answers

1. Production code implemented? Yes (the locked mechanism was already implemented; only broken imports/paths repaired).
2. Necessary tests run? Yes: candidate 71 passed; bootstrap/export/worker tests passed; probes passed.
3. Required training completed? Yes: Stage2 1000 epochs, Stage3 150 epochs.
4. Infra boundary respected? Mechanism/model/frozen targets unchanged; runtime repairs disclosed above.
5. Remaining executable task? No further run is authorized by the negative branch; the next version requires a new issue.

## Reproduction anchors

- Stage2 run: `stage2_4ef672ac6a7243b6871ef8b295517376`
- SID sha256: `69920877bb9a43ef96248d250964feff04145991082242ad0c9cd47b08518b8b`
- Stage2 checkpoint: `038e4faf8a2a94df8b762c13fc1e8e3ca8bae1e6feef76281575678847cf3ee2`
- Stage3 checkpoint: `dbf46aa4141ed1b4d2d56b6d374f8c073f2270bc67ff7d9f62cd1dc675510c42`
- Stage3 trace: `151869ca8836dc9b1996cce45cf65a0591bc1c753242d057a17cd2efd5200e0a`
- Stage3 trace merge: `rank_mismatches=0`, rows 24,772
