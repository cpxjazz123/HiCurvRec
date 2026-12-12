第一段实现完成,白盒 PASS(仅第一段,无训练)。

- 235 分量;`Z1=G(GZ)`,`Z2=Z3=Phase1 Z`(逐位)。
- valid 2,052;rank 32;beta rows 1,563。
- `P0` Z1 误差 `4.86e-14`;beta=0 三目标逐位;零曲率 gate 三层 Phase1。
- 分层损失:Q 前缀共享 head,L1/L2 beta>0,L3 valid,等权 1/3。
- target SHA `6d3f6ab2...`;digest `0b943123...`;target identity 入库;builder 可重建。
- 树内测试 **71 passed**;model 4/4;codebook 256;A/L SHA 未变。
- 未运行 Stage2/SID/Stage3/Stage4/R2/training。
