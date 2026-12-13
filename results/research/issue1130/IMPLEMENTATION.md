# Issue #1130 implementation

Tree: `stage2_RQ-VAE/TIGER_2018_graphrecip_v54_combheat_rq`.

`combheat.py` implements the fixed-graph combinatorial Laplacian
`L=D-A`, the PSD heat kernel `exp(-tL)`, component curvature gates, and the
single target mixture `(1-beta)Z + beta HZ`. The zero mode is the uniform
vector `1/sqrt(n)`, so `P0=11^T/n` and the uniform component mean is preserved.

The target is built by `results/research/issue1130/build_target.py`; target
identity is `results/research/issue1130/TARGET_IDENTITY.json` (a copy of the ignored `target/target_identity.json`). The
trainer imports `combheat` only for identity/target loading; no training path
was added.

`model/*.py` is byte-identical to
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq/model/*.py`;
codebook remains `(256,256,256)`.
