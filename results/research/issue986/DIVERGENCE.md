# Issue #986 DIVERGENCE — GrIS

`TIGER_2018_grisrq_rq` is the only arm whose four Phase A fields do not match
across independent processes. The observed span starts at the first batch /
initialisation and reaches the 10-epoch SID; repeating the pair produced
different hashes both times. The tree uses graph APPNP/anchor initialization and
KMeans codebook init; its `model/*.py` was not changed by this Issue.

Classification: **inherent/accepted for this Issue**, with the minimal span
`init_codebook/anchor graph → first optimizer step → epoch loss → SID`.
No formal Stage2 is authorized from this arm until a dedicated GrIS
determinism iteration narrows the first divergent op. All other 15 arms pass
all four fields.
