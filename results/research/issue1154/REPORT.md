# Issue #1154 report - v60f export and single-card protocol repair

## Root cause

`#1153`'s trainer table preserved Phase-1 L1 (`cadd88de...`, 9,922/9,922), but the
generic export boundary rebuilt tokens with plain `model.get_indices`, which uses
the trainable L1 path. It rewrote the final table to `dc17d011...` with
8,865/9,922 L1 and exposed that mixed prefix to Stage3.

## Implemented

1. **Tree-owned frozen-L1 export adapter**
   `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/v60_export.py`
   - `ExportRQVAE.get_indices` calls `W.forward_v60`; L1 comes from
     `W.frozen_l1`, L2/L3 from the trainable checkpoint.
   - `assert_frozen_l1` compares the final L1 column with authoritative Phase-1
     SID `221404d6...` and raises on any mismatch.
   - `write_manifest` / `validate_manifest` create and verify
     `STAGE2_MANIFEST.json` + `STAGE2_MANIFEST.sha256`, `stage2_changed=0`.
2. **Framework export hook** `tools/stage2_identity/export_check.py`
   - selects the tree adapter when present, asserts L1 before/after a rewrite,
     requires a valid manifest, and preserves source hashes on a L2/L3 rewrite.
3. **Trainer fail-fast** `train_rqvae.py`
   - asserts `VX.assert_frozen_l1(sid)` before writing the final table and writes
     the manifest at export completion.
4. **Single-card protocol**
   - `BATCH_SIZE_PER_RANK=1024`, `GLOBAL_BATCH_SIZE=4096`,
     `accumulation_steps(1)=4`; optimizer steps every 4 micro-batches (or last
     partial window).
5. **Half-split support** `half_split.py`
   - pure-query true/permuted `L1/L2/L3`, `L2|L1`, `L3|L2`, net hits; status
     `ATTRIBUTION_UNDERPOWERED` below 30% pure queries.
6. **Pre-registered baselines** `BASELINES.json`: Phase 1 `2,136`, S_single `2,166` (prior single-card 1024x4, 1000 ep, seed 42, Stage3 150 ep); S_single is reference only, primary gate Phase 1.

## Validation

| check | result |
|---|---|
| real v60 checkpoint via adapter | `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`, no rewrite |
| generic `get_indices` | 1,057/9,922 L1 mismatches -> assertion raises |
| real v60e rewritten table | manifest assertion raises |
| candidate tests | **26 passed** (18 + 8; issue text's 25 is stale) |
| Stage2 identity tests | **13 passed** |
| offline precheck | PASS; `l1_equal=true`; first-minibatch non-absorbable `0.808780` |
| frozen Delta | `f1ea4cc2...` unchanged |
| `model/*.py` | 4/4 hashes unchanged |
| training | none (issue forbids it) |

## Half split

v60e was COUNT_ONLY: no per-user predictions or decode trace exist. The issue
forbids a Stage3 rerun and rerank. Therefore the v60e entry is
`ATTRIBUTION_UNDERPOWERED` with 0 pure queries, while the analyzer and tests are
ready for a future run that has aligned per-user outputs.
