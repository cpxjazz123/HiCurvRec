第一段修复完成,白盒逐项 PASS(仅第一段,无训练)。

- D1-D3:使用对称零模 `v_C=D_C^{1/2}1/sqrt(V_C)`,`P0=v v^T`;`P0 Z'=P0 Z` 误差 `2.44e-14`。
- D2/D3:`beta=0` 为 Phase1 逐位,223/235 分量不再塌缩;逐分量 kappa=0 恒等。
- D4:删除树内 stale `target_identity.json`;target identity 入库,`build_target.py` 可确定性重建;重跑 SHA 不变。
- target SHA `a89e8ef2...`;digest `4e7792ee...`;rank 32;valid 2,052;235 分量。
- 新回归测试 `test_old_uniform_mean_formula_fails_regression` 证明旧 `(1-beta)mu+beta H` 公式通不过 `P0` 不变式。
- 树内测试 **71 passed**;model 4/4;codebook 256;graph A/L SHA 未变。
- 未运行 Stage2/SID/Stage3/Stage4/R2。

证据:`results/research/issue1123b/{CONTRACT,IMPLEMENTATION,WHITEBOX,TARGET_SUMMARY}.md/json`。
