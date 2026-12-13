# Issue #1134 implementation

Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v56_formannorm_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

`formannorm.py` computes augmented Forman `F=2-#triangles`, normalizes by the
fixed graph statistic `s=mean|F|`, uses `Fhat=F/s`, `t=e^-1`, the combinatorial
Laplacian `L=D-A`, and `Z'=(1-beta)Z+beta HZ` with uniform `P0=11^T/n`.

Target identity is `results/research/issue1134/TARGET_IDENTITY.json` (a copy of
the ignored `target/target_identity.json`). The `formannorm.py` docstring states
`F=2-#triangles`, `Fhat=F/mean|F|`, `t=e^-1`, `L=D-A`, and `P0=11^T/n`.
