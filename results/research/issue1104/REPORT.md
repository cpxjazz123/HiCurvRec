# Issue #1104 report - recip v41 directed-edge union graph

New tree `TIGER_2018_graphrecip_v41_uniongraph_rq` copied from the frozen recip
k64 baseline.  Only graph construction changes:

```
B = binary forward graph
A_union = B + B^T          # binary, symmetric, zero diagonal
T_union = k64 diffusion(A_union)   # rank 32, seed 42
```

Phase 1's reciprocal graph has 7,156 edges; the union graph has 230,728 edges
(forward 118,942 + reverse).  Codebooks remain 256/256/256; model files are
4/4 identical.  No edge weights, curvature, capacity, L1 prior, L3 bias/residual,
threshold, top-k, or per-motif branch.

## Verification

| check | result |
|---|---|
| candidate suite | **68 passed in 180.28s** |
| 4-rank gloo DDP | `DDP_OK world=4` |
| A_union binary/symmetric/zero diagonal, contains B and reverse | PASS |
| T_union differs from T_rec | union digest `2d785ec6...`; reciprocal `49c1d01c...` |
| k64/rank32/seed42 | PASS (`svd_k=64`) |
| codebook 256/256/256; model 4/4 | PASS |
| source scan no old components | PASS |
| no Stage2/SID/Stage3/Stage4/R2 | PASS |
