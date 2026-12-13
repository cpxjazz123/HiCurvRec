# Issue #1154 report - v60f export guard and 1024×4

**Status: PASS (offline implementation/tests; no training).**

- Trainer export now asserts final `item_sids.json` L1 against Phase1
  `221404d6...`; a plain `get_indices` path raises.
- `v60_export.ExportRQVAE` provides the generic export-check adapter with frozen
  Phase-1 L1 and trainable L2/L3; manifest pair records `stage2_changed=0`.
- Single-card micro-batch 1024 with 4 accumulation steps = global 4096.
- Frozen Delta `f1ea4cc2...`, collapse gate 0.7, `|cos|<0.9`, model 4/4
  preserved.
- `half_split.pure_query_report` implements pure-query true/permuted statistics
  and `ATTRIBUTION_UNDERPOWERED`; v60e had no trace, so no number is invented.
- Tests: **24 passed**.

No Stage2/SID/Stage3/Stage4/R2 training, no Stage3 rerank, no tuning.
