# Issue #844 RUN_LOG

- issue #844(body sha256 `364efb9f…`);锁定 SHA `967e3b6238`;INFRA_MODE FROZEN;树零 diff。
- 计划:Stage2 → C3 gate → Stage3(in-test trace)→ Stage4 → R2 → 配对报告 → 关闭。

## Stage2 (done)

- run `stage2_2a9c8e97e6b0424a886855bc812e6728`; smoke PASS; 4-rank DDP, per-rank 1024, global 4096, 1000/1000, exit 0.
- SID `c321a59e24e48c16c1a664e1fc9dd312084b51975c615735a2eb7816a343148a`.
- metrics: `l1_hard_er 18.9516`, collisions `0.975207/0.375630/0.051905`, occupancy `[246,255,256]`, P/N `0.111053/0.005860`, C `1.79491`, kernel drift **0.0**.
- C3 gate allow=true, **no warnings** (quant 0.0780, rank 7.088); binding `83c8ed62…`; layer record `e1bbbfe2…`.
