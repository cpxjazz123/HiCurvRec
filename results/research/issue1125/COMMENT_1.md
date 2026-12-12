预跑门禁 **PASS**,准备启动唯一一次 v51b 单卡 run:

- target SHA `a89e8ef2...`;digest `4e7792ee...`;rank 32;valid 2,052;235 分量。
- `P0` 误差 `2.4395e-14`;标准化后 `2.4120e-14`;identity 已入库。
- graph SHA `21307d05...`;model 4/4;codebook 256。
- Stage2 单卡 1000 epochs,micro 1024 × accumulation 4 = global 4096,seed 42;
  graph loss 在 epoch 500 前为 0 是协议行为,不会提前停止。
- Stage3 单卡 150 epochs,COUNT_ONLY;无 Stage4/R2/replay/multi-seed。
- 证据:`results/research/issue1125/PREFLIGHT.json`、`CONTRACT.md`、`DIAGNOSIS.md`。
