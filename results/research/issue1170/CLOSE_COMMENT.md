## #1170 v62 single-card Stage2/3 result

**NEGATIVE_VALID / V62_PREFIX_LEAK.**

- Stage2 `stage2_3727f119348042f7bfb443bf51dbb9a2`: 1000 epochs, single card,
  `1024×4=4096`; final SID SHA `1aed23ed9ba0...`; G1 `0/0`; anchor `0`
  mismatches; four-code unique `9,922/9,922`; G2 L1/L2/L3 token Jaccard
  `1.0/1.0/1.0`, L3 triple `0.294577`.
- Stage3 `Dec-14-2026_05-31-29`: 150 epochs, single card, seed 42, beam 20,
  `COUNT_ONLY`; L1 `10,364`, L2 `3,134`, L3 `2,391`, full `1,897`;
  R@10 `0.0765783950`.
- Gate: L1 `10,364 < 11,604` (`-1,240`); full `1,897 <= 2,136` (`-239`) =>
  `NEGATIVE_VALID / V62_PREFIX_LEAK`.
- The plain framework export rewrite was repaired through the v62 anchor-aware
  adapter using the existing checkpoint (no retraining); final SID matches the
  trainer backup and manifest.
- No Stage4/R2/rerank/multi-seed. v62 is stopped.
