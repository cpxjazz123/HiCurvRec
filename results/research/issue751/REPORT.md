# Issue #751 report — SVD diagnostics and K_geo v5

## Verdict
**Major recovery, target still not fully met.** v5 reaches **2,541 / 24,772** (R@10 **0.1025754885**): **+63** over K_geo v1 (#741, 2,478), **+67** over v4 (#749, 2,474), **+90** over the frozen baseline (2,451), and only **−69** versus #579 (2,610). It is the first K_geo variant close enough to justify a controlled migration test, but it is not equivalent to #579/#604.

## SVD / layout diagnostics
| statistic | value |
|---|---:|
| Stage3 layout v4 vs #579 | identical: 1024/rank, 4 ranks, global 4096 |
| sym kernel edge diff (max / mean) | 4.8797 / 0.3068 |
| smallest relative singular gap (top 12) | **0.00909** |
| principal cosine v4 vs #579 (min / median) | **0.8137 / 0.9955** |
| v4 vs #579 target pair-distance corr | 0.99518 |

The layout is not the explanation. The top-32 SVD subspace is near-degenerate, and tiny kernel differences are amplified by motif multiplicities; the `svds` basis therefore rotates even though the edge-weight correlation is 0.99990.

## v5 mechanism
- Kernel: same rank–amplitude v4 map, exactly matching #579's marginal (`0.160643–1.227049`, mean `0.671899`, enhanced `7.2943%`).
- Target construction: `graphcoord.truncated_svd` asks for a `2×rank` margin, groups singular values with relative gap `< 0.01`, canonicalises each group by diagonalising `U_gᵀ diag(1+0.5 sin(2πi/n)) U_g`, applies the largest-abs-positive sign rule, then truncates to 32.
- This is deterministic subspace stabilization inside the target builder, not a new kernel product and not a motif branch. Zero curvature still returns exactly 1.
- Target `0c2e6309…`; 9,913 valid.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `6af1097050a94a8a79a89a8be77490082ee233dc728bbc25dae5cb53732ef524` |
| L1 hard ER | 21.27726751 |
| L3 collision | 0.0345696432 |
| Stage3 hits | **2,541 / 24,772** |
| R@10 | **0.1025754885** |
| R@5 | 0.0818262554 |
| Stage3 protocol | clean MCP, 4×DDP, per-rank 1024, global 4096, 150 epochs, beam 20 |
| trace | 24,772 rows, `rank_mismatches=0` |
| checkpoint SHA | `8e14c38f77fd4fc776cf2f793ce473e274ed14a2140100a657c102ca0f243068` |

First loss: L1 12,070 / L2 7,967 / L3 1,332 / full 862; conditional L2|L1 0.372776, L3|L2 0.718691; zero-hit L1 0.487244, L2 0.808857, L3 0.862627, full 0.897425.

## Paired comparison
| reference | hits | delta | gained / lost |
|---|---:|---:|---:|
| baseline #501 | 2,451 | **+90** | 562 / 472 |
| #739 | 2,459 | +82 | 510 / 428 |
| v1 #741 | 2,478 | **+63** | 494 / 431 |
| v3 #748 | 2,466 | +75 | 495 / 420 |
| v4 #749 | 2,474 | **+67** | 492 / 425 |
| R2 163 | 2,550 | **−9** | 475 / 484 |
| #647 | 2,578 | −37 | 439 / 476 |
| #579 | 2,610 | **−69** | 417 / 486 |
| #604 | 2,611 | −70 | 429 / 499 |

## Decision
v5 is the current universal K_geo best and the first one whose gap to #579 is small enough to test transfer. It is **not** a replacement for #579 and does not satisfy the "approach 2,610" target by itself. The next step should be a controlled `graphm4` migration with the exact v5 target builder (stable SVD included), not further wedge marginal tuning; a second wedge iteration would be tuning against the same 24,772-row test.
