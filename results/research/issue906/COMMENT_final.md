## #906 第一段完成 — K_geo v28 统一核迁移至 graphm4

**判定:第一段 `PASS`。** v28 公式(与 #900 逐公式一致)已绑定 graphm4 自身冻结标定与
`graphm4.square_motif_adjacency`;`score/caps/amplitude/kernel_value` 与 graphwedge v28 **逐位一致**;
全量 52 tests 与真实 `world_size=4` DDP smoke 通过;**未启动任何 Stage2/SID/Stage3/Stage4 训练**,
`model/*.py` 4/4 逐字节一致。

| 验收 | 结果 |
|---|---|
| C1 复制/SHA | 17 文件:16 恰同、仅 `train_rqvae.py` 接线修改、5 新增;repo `8255c648…`、源树 `1165c4ed…`;`model/*.py` 零 diff |
| C2 公式/标定 | `c` 仅来自 issue553 `motif_m4_curvdiff_coords.npz`(sha `b04467a7…`,gain `0.1163752…`);`cp=2.0+0.5·tanh(aniso)`、`cn=2.0+1.5·nm`;零曲率/零增益 `K≡1` 且与 `graphm4.build_arrays` 逐位相等 |
| C3 单测 | 机制 **14 passed**(含逐位对比);全量 **52 passed**;去自环对称、同度拓扑(m4:8-cycle 无 4-ring motif)、未排序 CSR、gradcheck 非零、零权重 |
| C4 DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| C5 目标(只读) | sha `61718b9f…`、digest `407b073c…`、valid 9,754;`kernel_min=0.7929,q50=1.0,max=1.2523,mean=1.0151`;`cap_pos=2.3291`、`cap_neg=2.0`(m4 标定全正 → nm=0,未手调) |

硬约束核对:无 `beh`、无全图共现扩散坐标、`c` 不来自图曲率/度数/Jaccard、无模体分支、无固定曲率、
无 `K_-·K_+`。证据:`results/research/issue906/`(COPY_MANIFEST / MECHANISM_DIFF / TREE_SHA256SUMS /
BUILD_TARGET / PYTEST_KERNEL / PYTEST_FULL / DDP_SMOKE)。等待白盒审查后签发第二段实跑授权。
