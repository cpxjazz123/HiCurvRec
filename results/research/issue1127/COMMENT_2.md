Stage3 完成,结果 **NEGATIVE**。

- Stage2 `stage2_7cd4913ee97a4e4bbe8a2913bd4ffa78`,单卡 1000 epochs;SID `31ef8966...`,collision `0.0576497`。
- Stage3 单卡 150 epochs,COUNT_ONLY;`n_eval=24772`,`recall@10=0.0790005`。
- layer hits:L1 `10024`、L2 `2889`、L3 `2464`、full `1957`;first-loss `14748/21883/22308`;L2|L1 `0.2882`,L3|L2 `0.8529`。
- 主判据 `full > 2136` 未达到(`1957 <= 2136`);L1 `>11604` 未达到。
- 相对 v51b 改善(full +181,L1 +308),但仍低于 Phase 1;L2|L1 小幅下降,L3|L2 上升。
- Stage2 后 `changed=0`;无 Stage4/R2/replay/multi-seed。
- full-SID first-loss/逐层零命中 COUNT_ONLY 未提供,记为 `NOT_AVAILABLE`。
