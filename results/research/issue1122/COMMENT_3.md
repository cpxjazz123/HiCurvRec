Stage3 完成,结果 **NEGATIVE**。

- Stage2 `stage2_1e9b85fe23754e74823ed5765d59335c`,单卡 1000 epochs;SID `48e8c365...`,collision `0.055936`。
- Stage3 单卡 150 epochs,COUNT_ONLY;`n_eval=24772`,`recall@10=0.0663249`。
- layer hits:L1 `8153`、L2 `2503`、L3 `2102`、full `1643`;first-loss L1/L2/L3 `16619/22269/22670`;L2|L1 `0.3070`,L3|L2 `0.8398`。
- 主判据 `full > 2136` 未达到(`1643 <= 2136`);机制预期 L1 `>11604` 也未达到。
- Stage2 在 Stage3 后 `changed=0`(46 文件 manifest 校验 exit 0)。
- 未运行 Stage4/R2/replay/multi-seed;未调参重跑。
- Stage3 checkpoint `08ec884a...`;证据 `results/research/issue1122/{TEST_FINAL,STAGE3_RESULT,REPORT,VERDICT}.json/md`。
