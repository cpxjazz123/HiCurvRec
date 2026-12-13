## Issue #1154 completed - v60f export/accumulation repair

- Trainer export now asserts final SID L1 equals Phase-1 `221404d6...` on
  9,922/9,922; a deliberate plain `get_indices` path raises.
- Generic export_check uses `v60_export.ExportRQVAE` (frozen L1 + trainable
  L2/L3), so it no longer rewrites the prefix.
- `STAGE2_MANIFEST.json`/`.sha256` records `stage2_changed=0`, SID and source
  hashes; single-card is 1024×4 = global 4096.
- Pure-query half-split helper and underpowered flag added; v60e had no trace,
  so no pure-query number is claimed.
- Tests: **24 passed**. Frozen Delta/collapse/direction/model 4/4 preserved.
- No Stage2/SID/Stage3/Stage4/R2 training, no Stage3 rerank, no tuning.
