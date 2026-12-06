
## Results

- Stage2 `stage2_f6418e1794514f418b4d2eb5c2ba04a0`: exit 0, 4-rank/1024/1/4096, 1000 epochs;
  SID `0a45851e…`, L3 collision 0.031848, occupancy 251/256/256, `l1_hard_er` 15.8581,
  kernel audit drift 0.0.
- SID gate: `allow=true` (collision 0.03185 < 0.40; quant/rank warnings only).
- Stage3 `Dec-07-2026_01-15-41`: 150/150, **2,415 hits = 0.0974891**; gate 2,451 → **FAIL (−36)**;
  paired vs v5 #751 −126; Stage4 PASS; R2 `r2:genrec/404/`.
- No tuning, no second seed, no rerun of the mechanism (§19g).
