# Issue #1154 diagnosis

## Observed failure (#1153)

- Trainer table `item_sids.trainer.json` SHA `cadd88de...`: L1 equals Phase-1 SID
  `221404d6...` on 9,922/9,922 items.
- Final table `item_sids.json` SHA `dc17d011...`: only 8,865/9,922 L1; manifest
  `original_differing_items=1,057`, `rewritten_from_checkpoint=true`.
- Stage3 read the final table: L1 10,791, full 1,982.

## Competing explanations

| id | explanation | evidence |
|---|---|---|
| H1 | The generic exporter uses plain `model.get_indices`, not the v60 frozen-L1 wiring, so it rewrites L1. | Actual generic probe: 1,057 L1 mismatches; source uses adapter only when present (now). SUPPORTED |
| H2 | Training itself changed the frozen L1. | Trainer table is 9,922/9,922. REFUTED |
| H3 | A frozen-L1 adapter cannot reproduce L2/L3 from the checkpoint. | Adapter probe: `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`. REFUTED |
| H4 | COUNT_ONLY can still support pure-query half statistics without per-user outputs. | COUNT_ONLY writes no predictions/trace; only aggregate layer hits. REFUTED / `ATTRIBUTION_UNDERPOWERED` |
| H5 | The old single-card run used 4096 micro-batches instead of 1024×4. | #1153 metrics: per-rank 4096, accumulation implicit; implementation repaired to 1024×4. SUPPORTED |

## Root cause and fix

Root cause: the framework export boundary selected `model.get_indices` (plain
trainable L1) instead of the tree's frozen-prefix `forward_v60` path and had no
post-export L1 assertion.

Fix:

1. Tree-owned `v60_export.ExportRQVAE` emits L1 from `W.frozen_l1` and L2/L3
   from the trainable checkpoint via `W.forward_v60`.
2. `export_check` loads this adapter when `v60_export.py` exists, asserts frozen
   L1 before and after any rewrite, and validates the manifest pair.
3. Trainer asserts L1 and writes `STAGE2_MANIFEST.json/.sha256` with
   `stage2_changed=0` at export.
4. Single-card training uses 1024 micro-batches and 4 accumulation steps.
5. `half_split.py` provides the pure-query statistic, but v60e has no
   per-user outputs; status is `ATTRIBUTION_UNDERPOWERED`.

## Six implementation questions

1. Problem: final SID L1 is rewritten after the trainer preserved it.
2. Evidence: 1,057 actual generic L1 mismatches vs trainer 0.
3. Mechanism: adapter reuses `W.frozen_l1`; assertion makes the boundary fail-fast.
4. Difference: no new formula; only the export path is corrected.
5. Metric: L1 mismatches 0, `same_l1=1.0`, manifest `stage2_changed=0`.
6. If still failing: the adapter/assertion evidence localizes the remaining
   mismatch to the checkpoint/export boundary, not training.
