# Issue #1130 diagnosis

## Prior failure (#1129, v53)

| metric | Phase 1 | v53 | v52 | v51b |
|---|---:|---:|---:|---:|
| full | 2,136 | 1,725 | 1,957 | 1,776 |
| L1 | 11,604 | 8,589 | 10,024 | 9,716 |
| L2 | 3,732 | 2,521 | 2,889 | 2,814 |
| L3 | 2,788 | 2,159 | 2,464 | 2,255 |
| L2\|L1 | 0.3216 | 0.2935 | 0.2882 | 0.2896 |
| L3\|L2 | 0.7471 | 0.8564 | 0.8529 | 0.8014 |

v53 lost L1 relative to v52 and Phase 1; restoring L2/L3 to Phase 1 `Z` did
not recover L2. The L1 layer remains the primary failure layer. v51b used the
symmetric normalized Laplacian whose zero mode is `sqrt(d)`, so its uniform
mean was not invariant. v54 replaces only the operator with `L=D-A`, whose
zero mode is constant `1`.

## This stage

Implementation-only test: verify the uniform zero mode, `P0` preservation,
`beta=0` identity, zero-curvature Phase 1 identity, target SHA, and model/codebook
boundaries. No training or SID/Stage3 was run.
