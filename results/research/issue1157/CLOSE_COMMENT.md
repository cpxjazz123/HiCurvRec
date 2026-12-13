## Issue #1157 closeout

- Reclassified v60g as **NEGATIVE_VALID** without altering any #1156 evidence:
  export L1 frozen `0/9,922`, no collapse, Stage3 `full=1,857 <= 2,136`.
- Split the two gates: **export L1 token identity** (`0/9,922`) vs **Stage3
  generator L1 hits** (`10,410 != 11,604`). The latter is behaviour, not an
  export rewrite.
- Archived the full v51b–v60g ledger and first-stage-only v57/v59/v59b/v59c.
  Observed L3|L2 deltas are +0.0405…+0.1094, wider than the issue text's
  +0.029…+0.058; recorded exactly, not forced.
- Froze the Stage-2 graph-curvature v60 route; reopen requires a new mechanism,
  SID stability or `L2|L1↑` without `L1` decrease, and a per-query prediction
  channel for attribution.
- No Stage2/SID/Stage3/Stage4/R2, no rerun, no rerank, no tuning.
