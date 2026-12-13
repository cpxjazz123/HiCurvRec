## #1169 repair complete

- D4 is closed: each zero-flow case now carries its actual `T_v62` through
  `zero_flow_tokens` into `extend_anchor_collisions`; a moved-target control
  must raise.
- The real Phase-1 zero-flow test now exercises the four-column export path.
- Candidate **97 passed**, identity **18 passed**, freeze **10 passed**.
- `#1168/STATUS.json` now states `#1167=38` and `#1168=22` hashed files; all
  listed paths resolve, zero phantom SHA.
- No Stage2/SID/Stage3/Stage4 training/evaluation; no mechanism or target
  binary change.
