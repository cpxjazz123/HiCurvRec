## Issue #1156 result

The locked v60g run completed:

- Stage2: 1000/1000 epochs, SID `4df7bdb1...`, frozen L1 `0/9,922` mismatches, `stage2_changed=0`, last collapse `0.962086 >= 0.7`.
- Stage3: 150/150 epochs, COUNT_ONLY, `sid_sha256=4df7bdb1...`, test `Dec-13-2026_23-50-48`.
- Layer hits: `L1=10,410` vs `11,604`; `L2=2,982` vs `3,732`; `L3=2,375` vs `2,788`; `full=1,857` vs `2,136`.
- Gate: **INVALID_PREFIX_COUNT_FREEZE** because `L1 hits != 11,604`; `full <= 2,136` also misses the positive gate. No collapse. No second run, no Stage4/R2.
- Half-split unavailable: COUNT_ONLY writes no per-query predictions; only merged gate applies.

Evidence: `results/research/issue1156/` and the Stage2/Stage3 run directories.
