# Issue #469 run log

- 2026-12-02: implemented toolchain-only changes; no mechanism, training or
  replay.
- `results/research/issue139/decode_trace.py`: added competition scalar
  recording, extended writer/meta, legacy reader, normalized gap/sibling helpers.
- `stage3_T5Train/sid_beam_search.py`: same fields for actual test-time shard
  capture; no beam/score semantics changed.
- `results/research/issue139/backfill_derived_tables.py`: append only
  `L*_beam` and `target_L*_code` to the seven existing tables; write meta.
- Tables/meta rewritten in place; npz, predictions and `test_final.json` were
  not modified.
- Tests: `results/research/issue139/test_derived_table.py`,
  `test_decode_trace_shards.py`, `test_competition_trace.py` and
  `test_beam_tiebreak.py`: `13 passed`; the fake-T5 test records the live
  beam scalars, and the 4-rank merge test asserts they survive export.
- `backfill.json` records all seven tables, 24,772 rows each, 19 columns,
  matching meta columns/rows, npz/checkpoint/SID SHA.
- No Stage2/Stage3/Stage4 training, no replay, no SID rebuild.
