# Issue #1132 implementation

Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v55_formanheat_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

`formanheat.py` computes the augmented unit-weight Forman curvature
`F_e=2-#triangles(e)`, the combinatorial Laplacian `L=D-A`, the heat kernel
`exp(-tL)`, component gates, and `Z'=(1-beta)Z+beta HZ`. The zero mode is the
uniform vector `1/sqrt(n)`, so `P0=11^T/n`.

Target identity is `results/research/issue1132/TARGET_IDENTITY.json` (a copy of
the ignored `target/target_identity.json`). The v54 `combheat.py` docstring was
corrected to `L=D-A` / `P0=11^T/n`; its code and target are unchanged.
