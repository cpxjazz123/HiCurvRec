# Issue #1154 diagnosis - export rewrite and protocol gaps

## Root cause

The v60e trainer produced `item_sids.trainer.json` with L1 9,922/9,922 equal to
Phase1, but the generic framework `export_check` later loaded the checkpoint
through plain `model.get_indices` (no frozen-L1 wiring), rewrote
`item_sids.json` (`original_differing_items=1,057`), leaving 8,865/9,922 L1.
Stage3 read the rewritten table and returned L1 10,791 / full 1,982.

## Fixes

| gap | fix |
|---|---|
| no fail-fast | trainer export asserts final L1; regression test rejects plain path |
| generic export rewrites L1 | `v60_export.ExportRQVAE` adapter monkeypatches the package class after trainer import; `export_check` uses frozen L1 |
| no protocol manifest | `STAGE2_MANIFEST.json`/`.sha256`, `stage2_changed=0`, source/model hashes |
| 1024×4 missing | micro-batch 1024, accumulation 4, global 4096; tests for 1/2/4 ranks |
| half-split stats absent | read-only `half_split.pure_query_report`, underpowered flag |
| baseline ambiguity | future comparison preregistered Phase1 2,136 and S_single 2,166 |

## Knowledge

- H1 supported: export rewrite, not trainer math, caused the L1 loss.
- H2 supported: adapter/guard reproduces frozen L1; plain path fails.
- H3 untested: future pure-query attribution requires a non-COUNT_ONLY trace.
