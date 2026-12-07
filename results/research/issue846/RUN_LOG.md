# Issue #846 RUN_LOG

- issue #846(body sha256 `b54e69ce…`);INFRA_MODE FROZEN;禁训。
- 基线/复制:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq` → `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v23_rq/`;model 零 diff。
- 机制:`geokernel_v23_ffl.py`(v20 有向核 + `z_bal=z-alpha*q50(z)`)、`curvdiff_ffl.py`、稳定 SVD、trainer、tests。
- 目标 sha `e2db5b28…`,valid 6883;alpha=0,w=1,gate=0;vs v20/v9 Procrustes `2.36e-15`,vs v18 `0.0583`。
- 测试/DDP/红证见 PYTEST_FULL.log / DDP_SMOKE.log / RED_PROOF.log。
- 未启动任何 Stage2/SID/Stage3/Stage4。
