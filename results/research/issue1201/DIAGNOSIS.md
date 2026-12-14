# Issue #1201 diagnosis

## Observed

- At the audited builder, only evaluation keys were excluded from construction;
  2,104 support keys remained and the host test required `support_overlap > 0`.
- The #1200 report cited stale durations (`8.89s` / `34.22s`) relative to the
  stored logs.

## Root cause

`excluded_slice_edges`/the builder wiring did not include both held-out slices,
and the host assertion encoded the leak as expected behavior.  The report was
not generated from the canonical logs.

## Evidence

- `build_issue1196.txt` records the rebuilt constructor.
- `groups_stats.json` records `support_edges_in_construction=0`,
  `evaluation_edges_in_construction=0`, `construction_edges=70,979`, `k=0`.
- `pytest_full.txt`, `pytest_reference.txt`, `no_host_assets.txt` record the
  executed tests and exit codes.
