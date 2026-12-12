预跑门禁 **PASS**,准备启动唯一一次 v52 单卡 run:

- target SHA `04fb320f...`;digest `0b1c9092...`;rank 32;valid 2,052;beta rows 1,563。
- `P0` 误差 Z1/Z2 `2.42e-14 / 2.44e-14`;target identity 已入库。
- graph SHA `21307d05...`;model 4/4;codebook 256。
- Stage2 单卡 1000 epochs,micro 1024 × accumulation 4 = global 4096,seed 42。
- Stage3 单卡 150 epochs,COUNT_ONLY;无 Stage4/R2/replay/multi-seed。
