# Issue #843 RUN_LOG

- issue #843(body sha256 `b55f3cd6…`);INFRA_MODE FROZEN;禁训。
- 基线/复制:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` → `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v23_rq/`;model 零 diff。
- 机制:`geokernel_v23_recip.py`(v23 公式 + issue729 校准 + `reciprocal_adjacency`)、`curvdiff_mixed.py`、`zero_diag.py`、稳定 SVD、trainer、tests。
- 目标 sha `e662d6d1…`,valid 2052;alpha `7.649e-8`,w=1,gate≈1;vs v18 Procrustes `1.93e-8`。
- 测试/DDP/红证见 PYTEST_FULL.log / DDP_SMOKE.log / RED_PROOF.log。
- 未启动任何 Stage2/SID/Stage3/Stage4。
