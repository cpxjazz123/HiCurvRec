# Issue #834 RUN_LOG

- issue #834(body sha256 `12f38964…`);INFRA_MODE FROZEN;禁训。
- 基线/复制:`stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` → `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v22_rq/`;`model/*.py` 4/4 逐字节一致。
- 机制文件:`geokernel_v22_wedge.py`(v21 公式 + `w=(1-alpha)c/Σ|c|+alpha|c|/Σ|c|`)、`curvdiff_mixed.py`、`zero_diag.py`、`graphcoord.py`(稳定 SVD)、`train_rqvae.py`(ARM/target 绑定)、tests。
- `diagnose.py`:v11/v21 核权、局部 Spearman、扩散子空间、10-NN、SID/Stage3 transition(`DIAGNOSIS.json`)。
- `five_motif_check.py`:m3/m4/ffl alpha=0 精确;recip alpha=7.65e-8,kernel Δ 2.04e-8。
- 目标:`graphwedge_geokernel_v22_coords.npz` sha `59a717cc…`;vs v11 Procrustes `2.24e-10`。
- 测试:`56 passed`;4-rank gloo DDP PASS;红证(强制 signed)被捕获。
- 未启动任何 Stage2/SID/Stage3/Stage4。
