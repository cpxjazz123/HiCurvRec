# Issue #837 RUN_LOG

- issue #837(body sha256 `0eb617a9…`);INFRA_MODE FROZEN;禁训。
- 基线/复制:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` → `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v22_rq/`;`model/*.py` 逐字节一致。
- 机制:`geokernel_v22_m3.py`(v22 公式 + m3 校准 + `triangle_adjacency`)、`curvdiff_m3.py`、`zero_diag.py`、稳定 SVD、trainer 绑定、tests。
- 目标 sha `228f3bf4…`,valid 7852;alpha=0,anisotropy 0.15380,分数切换 0。
- Procrustes:v13 `0.008136`,v7 `0.148058`,#579 `0.406003`;谱 effrank 31.345(v13 31.343)。
- 测试/DDP/红证见 PYTEST_FULL.log / DDP_SMOKE.log / RED_PROOF.log。
- 未启动任何 Stage2/SID/Stage3/Stage4。
