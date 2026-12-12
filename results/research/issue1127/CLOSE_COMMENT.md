完成 v52 单卡 pilot;**NEGATIVE**。

- Stage2 `stage2_7cd4913ee97a4e4bbe8a2913bd4ffa78`:单卡 1000 epochs,exit 0;SID `31ef8966...`,collision `0.0576497`。
- Stage3 单卡 150 epochs,COUNT_ONLY:`n_eval=24772`,`recall@10=0.0790005`。
- layer hits:L1 `10024`、L2 `2889`、L3 `2464`、full `1957`;first-loss `14748/21883/22308`;L2|L1 `0.2882`,L3|L2 `0.8529`。
- 主判据 `full > 2136` 未达到;L1 预期 `>11604` 未达到。
- 相对 v51b 改善但低于 Phase 1;Stage2 后 `changed=0`;无 Stage4/R2/replay/multi-seed。
- 证据:`results/research/issue1127/{REPORT,VERDICT,STAGE2_EVIDENCE,STAGE3_RESULT}.md/json`。
- 下一步:新的非参 layer-specific target first-stage;不调 beta/t/top-k/gain/层级权重。
