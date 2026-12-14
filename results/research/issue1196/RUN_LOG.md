# Issue #1196 run log (no training)

1. Split training behavior into disjoint penultimate-row support and final-row
   recovery slices; zero-support filtered edges are excluded.
2. Rebuilt group 1/2/3 graphs and rank-32 targets; k=107 positive-support
   low-curvature candidates, with matched uniform backfill for groups 2/3.
3. Offline recovery recorded in `groups_stats.json` (not Stage3).
4. `python3.9 -m pytest tests -q`: **44 passed in 7.53s**.
5. No-host asset run: **42 passed, 2 skipped in 7.23s**.
6. No training, evaluation, SID export or replay.
