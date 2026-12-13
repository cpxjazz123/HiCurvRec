# Issue #1158 v60 family freeze archive

## Frozen baseline

- Phase 1: L1 11,604; L2 3,732; L3 2,788; full 2,136.
- v60g: export L1 0/9,922 mismatch; `stage2_changed=0`; Stage3 L1 10,410;
  full 1,857; valid negative.
- v60e: 1,982; invalid export rewrite; not a mechanism comparison.
- Source lock: `84dc01b215`; #1157 closed at `2026-12-13T13:46:30Z`.

## Frozen route

`v60` family and the current "prefix freeze / residual-stream shape mode"
Stage-2 graph-curvature route are archived. No rerun, no tuning, no new training
directory, no Stage3 retrieval-time rerank, no inference post-processing.

## Archived ledger (full)

v51b 1,776; v52 1,957; v53 1,725; v54 2,013; v56 1,879; v58 1,708;
v60e 1,982 (invalid); v60g 1,857 (valid negative). v57/v59/v59b/v59c stopped in
the first segment with no Stage3 result.

## Reopen

Only a new, non-tuning Stage-2 hypothesis satisfying G1–G4 may open v61. The
Stage-3 merge gate remains `full > 2,136`; no existing v60 result may be reused as
a positive.
