# Issue #1177 run log (no training)

- `python3.9 v63_target.py` -> target built, exit 0.
  - `T_kappa` moved rows: 1,580
  - `T63` moved rows: 72
  - relative norm: 0.06066315648260001
- `/home/wlia0047/ar57_scratch/wenyu/genrec_env_v2/bin/python3.9 -m pytest tests -q`
  - exit 0, 85 passed, 1 warning, 112.81s.
- G1 checker on the frozen Phase-1 four-code table: 0/9,922 prefix mismatches.
- No Stage2/SID/Stage3/Stage4 command was run; no tuning; no rerank/postprocess.
