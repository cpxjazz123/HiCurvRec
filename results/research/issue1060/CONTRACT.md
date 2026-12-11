# Issue #1060 contract — v25 L1-preserving two-scale edge weights

## Scope

Implementation-only, pilot-first, recip only. No Stage2/SID/Stage3/Stage4, no
other motif, no training. The source tree is copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

## Mechanism

For the frozen Phase 1 target chart:

```text
r_i = ||x_i|| / sqrt(dim)
c_i = r_i^2 - median_valid(r^2)
g   = 1 / (1 + std_valid(c))
```

Edge classes (motif-independent, from the frozen undirected graph only):

```text
local(i,j)      iff j is in top-k of i AND i is in top-k of j
                (order by (-weight, index))
long-range(i,j) otherwise
```

Weights:

```text
local:      w'_ij = w_ij                    (K = 1)
long-range: w'_ij = w_ij * exp(g*tanh(c_i*c_j))
```

`k = 8`. The kernel never touches a local edge; the adjacency stays symmetric,
positive, bounded and zero-diagonal, and the graph support is unchanged.

## Degeneration

`c = 0` or `g = 0` returns the frozen Phase 1 target arrays/digest bitwise and
does not run the edge builder.

## Outputs

`target_identity`/`graphcoord_summary.edge_weight` records branch, gain,
`local_top_k`, `kernel_local_all_one`, local/long-range edge counts and shares,
kernel min/max/mean/quantiles, edge fingerprint, frozen and ON digests.

## Boundaries

`model/*.py` 4/4 byte-identical; frozen targets unchanged; no per-motif branch
or lookup; no inference-time or Stage3 post-processing.
