# Issue #1170 verdict

**NEGATIVE_VALID / V62_PREFIX_LEAK.**

The single formal v62 run completed both stages with the frozen protocol. The
prefix-anchored L3 target did not protect the Stage3 first hop:

- L1 `10,364 < 11,604` (delta `-1,240`);
- full `1,897 <= 2,136` (delta `-239`);
- L2 and L3 also regress (`-598` / `-397`); the run cannot compensate for the L1 loss.

v62 is stopped. Do not rerun, tune the 80% constant, rerank Stage3, or start
Stage4/R2. The result is a valid negative and the next step is the documentation
review/freeze, not another training run.
