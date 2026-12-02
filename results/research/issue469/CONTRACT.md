# Issue #469 contract

- Mode: `FROZEN`, tooling-only. No structural signal, RQ-VAE, training or analysis
  change.
- New future trace fields: `L{1,2,3}_parent_score`, `L{1,2,3}_token_lp`,
  `L{1,2,3}_cut`, `L{1,2,3}_sib`, `L{1,2,3}_gap`, target codes and existing
  beam slots.
- Score convention: all stored score fields are fixed-point x1000.
  `gap = cut - parent_score/step - token_lp/step`; parent/token are raw
  accumulated log-score values and cut is the retained-slot threshold
  (`slot_scores[-1] / step`), not the EOS-hypothesis beam score. The sidecar records
  this convention.
- Export: 11 baseline columns + 12 competition columns, plus checkpoint/SID
  hashes. `decode_trace_table.meta.json` is mandatory and self-describing.
- Existing 7 tables: only `L*_beam` and `target_L*_code` may be appended; no
  gap/sib reconstruction, no npz/predictions/test_final rewrite, no replay.
- Reader: absent competition columns are `None`/unknown, never zero. Meta
  columns and rows must match the CSV.
