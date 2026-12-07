## #904 第一段完成 — K_geo v30 稳峰强阻尼统一核

**判定:第一段 `PASS`。** 机制按冻结公式实现,全部单测与真实 `world_size=4` DDP smoke 通过;
**未启动任何 Stage2/SID/Stage3/Stage4 训练**,`model/*.py` 4/4 逐字节一致。

| 验收 | 结果 |
|---|---|
| C1 复制/SHA | 16 文件:15 恰同、仅 `train_rqvae.py` 接线修改、6 新增;repo `2569d96e0c`、源树 `1165c4ed…`;`model/*.py` 零 diff |
| C2 公式 | `cp=1.85+0.35·tanh(aniso)`、`cn=2.60+1.60·nm`、`amp=cp·tanh(max(u,0)/cp)+cn·tanh(min(u,0)/cn)`、`K=exp(clip(gain·amp,−50,50))`;`c` 仅来自 issue572 冻结校准(`28750276…`) |
| C3 单测 | 机制 **13 passed**;全量 **49 passed**;零曲率 `K≡1` 与欧氏 `build_arrays` 逐位相等;`curvdiff` gradcheck 非零;四模体无分支 |
| C4 DDP | `DDP_OK world=4 loss=1.63077152 coord=0.00829349` |
| C5 目标 | sha `58fc9996…`、digest `a1f922d8…`、valid 9,913;`kernel_min=0.3441,q50=1.0,max=1.6813,mean=0.94247`(vs v28 `0.4183/1.7062/0.9510`,强阻尼+稳峰) |

硬约束核对:无 `beh`、无全图共现扩散坐标、`c` 不来自图曲率/度数/Jaccard、无模体分支、无固定曲率、
无 `K_-·K_+`。证据:`results/research/issue904/`(`COPY_MANIFEST`/`TARGET_AUDIT`/`MECHANISM_DIFF`/
`PYTEST_KERNEL`/`PYTEST_FULL`/`DDP_SMOKE`/`BUILD_TARGET`)。等待白盒审查后签发第二段实跑授权。
