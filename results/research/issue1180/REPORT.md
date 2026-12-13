# Issue #1180 historical failed run

This directory annotates the failed formal Stage-2 run
`stage2_93bd8c735c2842d68e795cf0799e273f` (1,000 epochs, exit 1 at export).

- Raw three-code unique: `5,191 / 9,922`; collision `0.476819`.
- `G1 = null`; no SID, no Stage3/Stage4/R2.
- The run was started from the `5102acc770` snapshot; later code changed the
  export path. `HISTORICAL_FAILED_RUN.json` records this without changing the
  historical metrics.
- Receipt conflicts and their fixes are tracked in issue #1181.
