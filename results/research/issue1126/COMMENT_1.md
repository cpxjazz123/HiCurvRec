第一段实现完成,白盒 PASS(含 1 条规格说明;仅第一段,无训练)。

- 235 分量;`Z1=G(GZ)`、`Z2=GZ`、`Z3=Z`;valid 2,052;rank 32;beta rows `1,563`。
- `P0` 误差 Z1/Z2 `2.42e-14 / 2.44e-14`;beta=0 三目标逐位等于 Z;零曲率 gate 三层均 Phase1。
- 分层损失:Q1/Q2/Q3 共享 head,L1/L2 只在 beta>0 行,L3 全 valid,等权 1/3;Q1+Q2+Q3=quantized。
- target SHA `04fb320f...`;digest `0b1c9092...`;target identity 入库;`build_target.py` 可重建。
- 规格说明:`G²=G(GZ)` 已实现;实际 beta<1 时 `G²` 不等于 `exp(-2tL)`(差值 `3.058`);beta=1 合成检验 `1.49e-13`。
- 树内测试 **71 passed**;model 4/4;codebook 256;A/L SHA 未变。
- 未运行 Stage2/SID/Stage3/Stage4/R2/training。
