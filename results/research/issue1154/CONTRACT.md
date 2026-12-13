# Issue #1154 contract - v60f export and protocol repair (no training)

**INFRA_MODE = BUILD.** The issue explicitly authorizes a public export-path change:
“**修复 Stage 2 导出路径并加 fail-fast 硬断言**”. The only public file changed is
`tools/stage2_identity/export_check.py`; the authorization and hashes are in
`INFRA.md`. No Stage2/SID/Stage3/Stage4/R2 execution is permitted.

## Target root cause

`#1153` proved that the trainer's table preserved Phase-1 L1 (`cadd88de…`,
9,922/9,922), but the generic checkpoint exporter loaded a plain `model.RQVAE`
and called `get_indices`, which uses the trainable encoder's L1 path. It rewrote
the final table to `dc17d011…` with 8,865/9,922 L1. Stage3 then read the mixed
table (`L1=10,791`, `full=1,982`).

## Required implementation

1. Export must use the tree's frozen-prefix wiring, not the plain trainable
   `get_indices` path. The adapter is `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/v60_export.py`
   and must call `W.forward_v60` / `W.frozen_l1`.
2. The final `item_sids.json` L1 must be asserted against authoritative Phase-1
   SID `221404d6…` on 9,922/9,922 items before it is accepted; a mismatch raises.
3. The generic exporter must use the tree-owned adapter when present, validate
   `STAGE2_MANIFEST.json` / `STAGE2_MANIFEST.sha256`, require `stage2_changed=0`,
   and regenerate the manifest if a L2/L3-only rewrite occurs.
4. Single-card protocol: `micro_batch=1024`, `grad_accum=4`, global 4096.
5. Half-split support: a pure-query analyzer over existing aligned outputs; no
   Stage3 rerank or post-processing. With COUNT_ONLY and no predictions, the
   result is explicitly `ATTRIBUTION_UNDERPOWERED`, never fabricated.
6. Preserve `frozen_delta_sha256=f1ea4cc2…`, `collapse_gate>=0.7`,
   `|cos|<0.9`, `model/*.py` 4/4, `skipif` tests, and both baselines
   Phase 1 `2,136` and S_single `2,166`. `S_single` is the prior single-card baseline from #1153 (1000 ep, seed 42, Stage3 150 ep); it uses the same single-card 1024x4 protocol and is a reference only. The primary gate remains Phase 1 `2,136`; neither baseline may be substituted for the other.

## Acceptance

| item | required |
|---|---|
| export adapter actual probe | `same_l1=1.0`, `differing_items=0`, no rewrite |
| generic path regression | real v60e table fails `assert_frozen_l1` (1,057 mismatches) |
| fail-fast test | wrong L1 triggers `RuntimeError`; real rewritten table fails |
| manifest | `.sha256` matches, `stage2_changed=0`, SID and L1 audit match |
| accumulation | `1024*1*4=4096`; step due at 4th/last micro-batch |
| half split | analyzer/test; v60e `ATTRIBUTION_UNDERPOWERED` (COUNT_ONLY no predictions) |
| no training | Stage2/SID/Stage3/Stage4/R2 not run |
| preservation | frozen Delta hash, model 4/4, gates, skipif tests |
