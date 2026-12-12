第一段修复完成,白盒 PASS(仅第一段,无训练)。

- 对称零模 `v_C=D_C^{1/2}1/sqrt(V_C)`,`P0=v v^T`;`P0 Z'=P0 Z` 误差 `2.4395e-14`。
- `beta=0` 为 Phase1 逐位;223/235 分量保持 Phase1 行,不再使用均匀 `mu_C`。
- 逐分量 `H_t^C` 对称/PSD/有限;beta `[0,1)`;kappa=0 gate Phase1 逐位。
- target SHA `a89e8ef2a8999dcaf651e245f6193a83f48b5918b08784a622e0963fdeb296a5`;
  digest `4e7792eeed276bf4a2e77fd0c957b160b6804535306ed1622a768bdcdf7cba30`;
  rank 32;valid 2,052;235 分量。
- 旧 uniform-mean 公式的回归测试失败,新实现通过;full tree **71 passed**。
- 删除 stale tree identity;target identity 入库;`build_target.py` 重跑 SHA 不变。
- 未运行 Stage2/SID/Stage3/Stage4/R2/training。
- 证据:`results/research/issue1123b/`。
