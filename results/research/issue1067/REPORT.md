# Issue #1067 report - v28 post-hoc L3 calibration, recip pilot

## Stage2 (single-card, 1000 epochs)

- run `stage2_15cbe0eaec814f62aaa3226bd7af7c99`; SID `126ab0b4edebf8891f6e2128580e1e680adba3fa7878f39f9365238b369ac4be`; collision `0.066720`.
- L1/L2 prefixes are bitwise v26; L3 calibration changed 264 / 9,922 tokens.
- Target unchanged: `49c1d01c69f3eae544dd35c2f3a0760d9333f1f855856be0674c94fb11ee7130`; export check 0 differing items.
- Stage3 gate: collision 0.0667 < 0.40; quant_error 0.0652; effective rank 5.28.

## Stage3

Pending 150-epoch run `TIGER_2018_graphrecip_v28_l3posthoc_rq`.
