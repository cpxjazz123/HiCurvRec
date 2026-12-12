第一段实现完成,白盒 PASS(仅第一段,无训练)。

- tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v51_compheat_rq`
- 235 个弱分量;每个 `L_C` 热核 `H_t^C` 对称/PSD/有限
- `beta_C=mean|κ_C|/(1+mean|κ_C|)` range `0.0..0.33333`;223 个分量为 `beta=0`,其 target 行严格等于 active `mu_C`
- `beta=0` 恒等 = 分量均值;`κ=0` gate 与 Phase1 逐位一致
- target SHA `71466f04...`;digest `d7c01be6...`;rank 32;valid 2,052
- 测试 `70 passed`;model 4/4;codebook 256;graph SHA 未变
- 未运行 Stage2/SID/Stage3/Stage4/R2

证据:`results/research/issue1123/{CONTRACT,DIAGNOSIS,WHITEBOX,REPORT,VERDICT}.md`。
