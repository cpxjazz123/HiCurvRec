# Issue #1167 check 2 - full four-code uniqueness

- Candidate rows: 9,922.
- Unique four-tuples: 9,922; conflicts: 0.
- Anchor full-row mismatches: 0.
- Tail L1 mismatches: 0; tail L2 mismatches: 0.
- `g1_check.py`: `pass=true`, `col1=0`, `col2=0`.
- Zero-flow path: complete four-code table equals Phase 1 bitwise.
- The offline candidate uses archived v61 SID L3 tokens only as a tail
  surrogate for the export map; no Stage2/SID export was run.
