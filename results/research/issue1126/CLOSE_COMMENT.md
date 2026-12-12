第一段完成,白盒 PASS(含规格说明;无训练)。

- 235 分量;`Z1=G(GZ)`、`Z2=GZ`、`Z3=Z`;valid 2,052;rank 32;beta rows `1,563`。
- `P0` 误差 `2.42e-14 / 2.44e-14`;beta=0 三目标逐位;零曲率 gate 三层 Phase1。
- 分层前缀损失:L1/L2 beta>0,L3 valid,等权 1/3,共享 head;Q 前缀和等于 quantized。
- target SHA `04fb320f...`;digest `0b1c9092...`;target identity 入库;builder 可重建。
- 规格说明:`G²=G(GZ)` 精确;`exp(-2tL)` 只在 beta=1 等价;实际 beta 差异 `3.058`,已记录,不静默改写。
- 树内测试 **71 passed**;model 4/4;codebook 256;A/L SHA 未变。
- 未运行 Stage2/SID/Stage3/Stage4/R2/training。
