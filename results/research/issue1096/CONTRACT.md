# Issue #1096 contract - recip v39 node potential (no training)

## New candidate

`stage2_RQ-VAE/TIGER_2018_graphrecip_v39_nodepot_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

## Mechanism

```
c_i  = CANP scalar curvature score from issue729 calibration
gate = 0 if g=0 or all(curvatures)=0 else 1
K_ij = exp(-(|c_i| + |c_j|)), i != j
W'   = W o K; symmetric; zero diagonal; W'/max(W')
T_on = rank-32 diffusion coordinates(W')
```

`g=0`/zero curvature loads the frozen Phase1 target bitwise, no normalization.
No pairwise curvatures, two-hop, L1 prior, L3 bias, L3 residual, token/usage/
trigram, post-hoc, or per-motif branch.

## Boundary

Only first-stage implementation and unit tests.  No Stage2/SID/Stage3/Stage4/
R2.  `model/*.py` 4/4 identical; frozen target/calibration/graph unchanged.
