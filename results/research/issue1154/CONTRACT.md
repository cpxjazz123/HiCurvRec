# Issue #1154 contract - v60f export/accumulation repair

INFRA_MODE = FROZEN. No Stage2/SID/Stage3/Stage4/R2 training; no Stage3
rerank/post-processing.

## Export

- The trainer final export uses `v60_wiring.encode_tokens` (frozen Phase-1 L1)
  and asserts `item_sids.json` L1 equals authoritative Phase1 SID
  `221404d6...` on 9,922/9,922 before writing.
- The generic `export_check` adapter is `v60_export.ExportRQVAE`; it loads a
  plain trainable checkpoint for L2/L3 and calls `W.forward_v60` with the frozen
  Phase-1 model. It never recomputes L1 through the plain `RQVAE.get_indices`.
- A deliberate plain-`get_indices` test must raise the frozen-L1 assertion.
- `STAGE2_MANIFEST.json` and `STAGE2_MANIFEST.sha256` record the final SID,
  Phase1 SID, `stage2_changed=0`, source/model hashes, and the L1 audit.

## Protocol

- Single-card micro-batch `1024`, gradient accumulation `4`, global `4096`,
  seed 42, 1000 epochs; four-card `1024 x 4` gives global 4096 as well.
- Frozen Delta SHA `f1ea4cc2...`; collapse gate `>=0.7`; direction
  `|cos| < 0.9`; `model/*.py` 4/4 euclidean_5motif.
- Future comparison must report both Phase 1 `full=2,136` and single-card
  baseline `S_single=2,166`.

## Half-split

`half_split.pure_query_report` uses the three-item triplet arm; if pure queries
are below 30%, report `ATTRIBUTION_UNDERPOWERED`. This issue only supplies the
read-only analysis implementation; the v60e run has no per-query trace because
it used COUNT_ONLY, so no pure-query number is fabricated.
