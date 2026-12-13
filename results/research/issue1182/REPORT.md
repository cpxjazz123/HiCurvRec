# Issue #1182 - v63 export bypass, skipif, source identity and receipt cleanup

## Fixed

1. **Export path:** `ExportRQVAE.export_sid()` no longer pads a zero L4.
   Three-column tokens go through `v63_export.extend_collisions()`; four-column
   input must already be unique. `build_item_sids()` enforces frozen L1/L2,
   G1=0 and four-code uniqueness, with an optional Phase-1 token argument for
   synthetic tests.
2. **Regression coverage:** `tests/test_v63_collision.py` has host-asset
   `skipif` and a 5,191/9,922 collision test through
   `ExportRQVAE.export_sid()`.
3. **Fail-closed source identity:** the Stage-2 child receives
   `GENREC_SOURCE_DIGEST`, `GENREC_GIT_COMMIT` and `GENREC_RUN_ID`; the v63
   trainer rejects missing/mismatched workspace identity, and the receipt
   helper rejects a missing git HEAD.
4. **Receipt cleanup:** issue1180/issue1181 paths were rechecked; the
   issue1181 full log is now the 94-test run, and all receipt hashes match.

## Verification

| check | result |
|---|---|
| targeted v63 tests | `22 passed in 16.99s` |
| receipt tests | `4 passed in 0.20s` |
| full candidate suite | `97 passed in 52.10s` |

No training, Stage-2 launch, Stage3/4/R2, replay, rerank or postprocess.
