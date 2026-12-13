v59 第一段完成:实现 + 单测 + 离线划分诊断(未训练)。

- 树:`stage2_RQ-VAE/TIGER_2018_graphrecip_v59_l1curv_rq`;target 逐位未动,L2/L3 不进入机制。
- 曲率:`F_orth` 度分层残差 + `Fhat` 归一化;有符号 `c=exp(clip(z,-3,3))`;`rho(c,degree)=0.051238 ≤0.3`。
- `eta=59.359652` 闭式;ICM 单趟/收敛,capacity=Phase1 最大桶 172;零流/`eta=0` 逐位回退。
- 全树 **72 passed**;v59 单测 **8 passed**;`model/utils.py` 只加 `random_state=42`,其余 3/4 字节一致。
- 离线诊断(2,052 active,3,578 edges):改派 `1,057/2,052=51.51%`;cut 降幅 `55.85%`;全局置换 `53.25%`;度匹配 `48.91%`;Jaccard 0.763/0.859。
- 预注册上界 10% 被突破 → **UNSTABLE**;不进入 Stage2/SID/Stage3,不调参、不重跑。
