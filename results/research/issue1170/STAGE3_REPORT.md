# Issue #1170 - Stage3 result

- Single-GPU formal run, 150/150 epochs, seed 42, beam 20, COUNT_ONLY.
- SID `1aed23ed9ba04d4bb173834d37a7a5dd545b0c708d03bd877161acdf7b3cc833`.
- n_eval `24,772`; `R@10=0.07657839496205393`.
- Layer hits: L1 `10,364`, L2 `3,134`, L3 `2,391`, full `1,897`.
- Baseline Phase-1: L1 `11,604`, L2 `3,732`, L3 `2,788`, full `2,136`.
- Delta: L1 `-1,240`, L2 `-598`, L3 `-397`, full `-239`.
- Ratios: `L2|L1=0.3023929`, `L3|L2=0.7629228`, `full|L3=0.7933919`.
- Gate: `L1 < 11,604` -> **`V62_PREFIX_LEAK` / `NEGATIVE_VALID`**.
- `full <= 2,136` also fails the positive gate.
- No rerank, inference postprocess, replay, Stage4/R2, or rerun.
