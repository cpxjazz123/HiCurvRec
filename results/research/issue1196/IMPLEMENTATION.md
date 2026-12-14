# Issue #1196 corrected implementation (issue #1202)

## Formula

For an original edge `(u,v)` with `p=min(du,dv)`, `q=max(du,dv)`, triangle
count `s1`, and simple 4-cycle count `s2`:

```
F(u,v) = 2/du + 2/dv - 2 + (2/q)*(s1 + s2 - 1) + (1/p)*s1
```

Edges with `min(du,dv) <= 1` are assigned `0.0`.

## Event-level split

- construction: train rows before each user's last two rows; support and
  evaluation rows are never consumed. Support edges remaining from earlier
  user histories are allowed (event-level, not global edge deletion).
- support: penultimate row per user; offline recovery: final row per user;
  support/evaluation keys are disjoint; val/test are never read.
- Host: construction 74,565 edges; support edges present 2,104; evaluation keys present in construction
  1,482; they are removed from offline evaluation, leaving 20,189 pairs.
- k=7 positive-support low-curvature backfills; groups 2/3 each 68,927 edges.
- group3 target SHA-256 `e7f803a69293f1b8bea88eaa9378de60e4695971b6f2224c2b57f35255e9024c`.
- Offline recovery pairs 17,887 / 17,903 / 17,887; R@10
  `0.008666 / 0.008602 / 0.008666`.
