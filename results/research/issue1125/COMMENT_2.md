Stage3 完成,结果 **NEGATIVE**。

- Stage2 `stage2_e29585675ae6472089cd03fa7d286b8d`,单卡 1000 epochs;SID `61c56658...`;collision `0.045051`。
- Stage3 单卡 150 epochs,COUNT_ONLY;`n_eval=24772`,`recall@10=0.0716938`。
- layer hits:L1 `9716`、L2 `2814`、L3 `2255`、full `1776`;first-loss L1/L2/L3 `15056/21958/22517`;L2|L1 `0.2896`,L3|L2 `0.8014`。
- 主判据 `full > 2136` 未达到(`1776 <= 2136`);机制预期 L1 `>11604` 未达到。
- 相对 v50 有改善(full `1643 -> 1776`,L1 `8153 -> 9716`),但仍低于 Phase 1。
- Stage2 在 Stage3 后 `changed=0`(45 文件 manifest 校验 exit 0)。
- 未运行 Stage4/R2/replay/multi-seed;未调参重跑。
- Stage3 checkpoint `561aa6ce...`;`full-SID first-loss`/逐层零命中 COUNT_ONLY 未提供,记录为 `NOT_AVAILABLE`。
