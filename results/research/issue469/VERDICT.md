# Issue #469 verdict

| Requirement | Actual | Evidence | Verdict |
|---|---|---|---|
| New decode scalars for parent score/token lp/cut/sib/gap | Added to both trace paths; fixed-point x1000 | `test_derived_table.py`, source | PASS |
| Handcrafted beam three cases | sibling crowding (`sib>1`, small positive gap), cross-parent (`sib==1`, large positive gap), local rank≥20 still defined | `test_handcrafted_beam_gap_sign_and_sibling_count` | PASS |
| Live beam records retained-slot fields | fake T5 with 4 slots/8 candidates records parent/token/cut/sib/gap; catches `fill` shape and EOS-cut mistakes | `test_competition_trace.py` | PASS |
| Normalization not mixed | raw-scale counterexample has opposite sign; normalized gap test | same test | PASS |
| Extended CSV columns and target codes/beam | 11 + 12 columns for future traces | `test_extended_table_writes_gap_sib_codes_beam_and_meta` | PASS |
| Legacy 11-column read marks missing unknown | `read_derived_table` returns `None`, not 0 | `test_legacy_table_reader_marks_competition_columns_unknown` | PASS |
| Meta validation | header/rows mismatch rejected; seven real metas match | tests + `backfill.json` | PASS |
| Existing seven tables only add derivable fields | 7 tables, 24,772 rows; target/beam appended; no gap/sib | `backfill.json` | PASS |
| No npz/prediction/test_final rewrite | backfill reads only; npz SHA unchanged | script/backfill evidence | PASS |
| Shard path carries new fields | `sid_beam_search`, shard collection and 4-rank merge extended | `test_merge_carries_competition_fields_from_all_ranks` | PASS |
| No beam/score/SID semantics change | only trace arrays; no `_sorted`/argmax/SID edit | diff review | PASS |

Tests: `13 passed` (`test_derived_table.py`, `test_decode_trace_shards.py`, `test_competition_trace.py`, `test_beam_tiebreak.py`).
No training, replay or SID export was executed.
