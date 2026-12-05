# Issue #650 verdict - Forman gate

## Acceptance

| 条目 | 要求 | 实际 | 证据 | 判定 |
|---|---|---|---|---|
| 实现 | 从 graphcoord graphwedge 复制，Forman gate 原样实现 | 新树 `TIGER_2018_graphwedge_formangate_rq`; 48 tests | `PROVENANCE.json` | PASS |
| 单测 | c=0、Forman 小图、全闭图、gate=0/1、真实核审计、grad、DDP | 48 passed; grad PASS; DDP world=4 | candidate logs | PASS |
| 真实核 | 不超过 #579 基核 | min `1.0<=1.034806`; max `1.2670807<=1.2670807`; weight mean `0.6718894<=0.6718922` | identity | PASS |
| Stage2 | 4 rank, 1000 epochs, seed 42 | `stage2_e57410f357644aafb6c488a2bb3e8b75`; collision `0.0393066` | metrics | PASS |
| SID 准入 | allow, collision<0.4 | allow true, 0.039307 | stage3_start | PASS |
| Stage3 | 150 epochs, beam 20, same-run trace | 2,442 / 24,772 (`R@10=0.0985790`) | test_final/trace | PASS |
| Stage4 | PASS / archive_ready / issues=[] | PASS | audit_20261205T060016Z | PASS |
| R2 | 六件套 | `r2:genrec/349/` | ledger | PASS |
| 闸门 A | >=2,481 | **2,442; -39** | paired | **FAIL** |

## Forman audit
Q10/Q50/Q90/mean `-503/-109/-26/-184.255`; bridge share `0.9999827`. Spherical kernel min/max/mean `1.0/1.2670807/1.1522387`; weight mean `0.6718894`. Only the rare `F>0` (closed) edges are Euclidean.

## Paired deltas
#501 -9; #647 -136; #579 -168; #646 -18; R2 163 -108; R2 123 -124; base_rq +349.

## First loss
L1 12,374 / L2 7,730 / L3 1,414 / full 812; conditional L2|L1 `0.376512`, L3|L2 `0.697087`, full|L3 `0.750461`. Zero-hit shares: L1 `0.4995`, L2 `0.3120`, L3 `0.0571`, full `0.0328`.

## Decision
Implementation is correct (zero defects; gate tests and kernel envelope pass), but the mechanism does not clear gate A: 2,442 < 2,481 and it is 9 hits below the open-wedge baseline #501. Retire FormanGatedCurvKernelRQ and return to graphwedge next round.
