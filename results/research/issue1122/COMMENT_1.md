已冻结本 issue 的检查清单与预训练准入:

- `INFRA_MODE = FROZEN`;Issue 只授权一次单卡 Stage2/Stage3,未授权公共 Infra 修改。
- 训练判定:必须训练;验收指标来自新的 Stage2/Stage3 权重。
- source lock `62bbd5d839`;tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq`;
  target SHA `7a469de9...`,digest `2bb1a119...`,rank 32,valid 2,052。
- Stage2:单卡,micro 1024 × accumulation 4 = global 4096,1000 epochs,seed 42,一次运行。
- Stage3:单卡,150 epochs,seed 42,beam 20,`GENREC_COUNT_ONLY=1`;无 Stage4/R2/replay。
- 判定:`full > 2136` positive;`full <= 2136` negative;机制预期 L1 > 11,604。

证据:`results/research/issue1122/{RUN_LOG,CONTRACT,DIAGNOSIS,HYPOTHESES,PROGRESS}.md/json`。
