完成 v51b 单卡 pilot;**NEGATIVE**。

- Stage2 `stage2_e29585675ae6472089cd03fa7d286b8d`:单卡 1000 epochs,exit 0;SID `61c56658...`,collision `0.045051`。
- Stage3 单卡 150 epochs,COUNT_ONLY:`n_eval=24772`,`recall@10=0.0716938`。
- layer hits:L1 `9716`、L2 `2814`、L3 `2255`、full `1776`;first-loss `15056/21958/22517`;L2|L1 `0.2896`,L3|L2 `0.8014`。
- 主判据 `full > 2136` 未达到(`1776 <= 2136`);L1 预期 `>11604` 未达到。
- 相对 v50 改善但低于 Phase 1;Stage2 后 `changed=0`;无 Stage4/R2/replay/multi-seed。
- 证据:`results/research/issue1125/REPORT.md`、`VERDICT.md`、`STAGE2_EVIDENCE.json`、`STAGE3_RESULT.json`。
- 下一步:layer-specific / component-spectral first-stage issue;不调 beta/t/top-k/gain。
