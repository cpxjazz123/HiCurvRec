## 结论:PASS(第一段)

- 树:`stage2_RQ-VAE/TIGER_2018_graphrecip_v54_combheat_rq`。
- 算子:`L_C=D_C-A_C`;`H_t=exp(-tL_C)`;`t=exp(-mean|kappa|)`。
- target:`Z'=(1-beta)Z+beta H_t Z`;零模 `1/sqrt(n)`,`P0=11^T/n`。
- target `(9922,32)`,valid 2,052,rank 32,235 分量;beta `[0,1/3]`,均值 `0.00907398`,223 个零分量。
- `P0` 误差 `1.78e-14`;target SHA `b781a743...`;digest `fd618d43...`。
- `model/*.py` 4/4;codebook `256`;全树测试 **73 passed**。
- 未运行 Stage2/SID/Stage3/Stage4/R2/replay/training/tuning。
