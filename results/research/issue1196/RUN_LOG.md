# Issue #1196 run log (no training)

1. Added `balanced_fallback.py` and `build_issue1196.py` to the new
   `TIGER_2018_graphm4_bffallback_rq` candidate.
2. Computed original-graph Balanced Forman curvature and train-only final-row
   next-purchase support.
3. Built group 1/2/3 graphs and rank-32 targets; k=256 with uniform backfill
   weights for groups 2 and 3.
4. Offline recovery diagnostics recorded in `groups_stats.json` (not Stage3).
5. Ran `python3.9 -m pytest tests -q`: **44 passed in 7.24s**.
6. No training, evaluation, SID export or replay.
