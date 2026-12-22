# Issue #1208 contract

## Frozen arm set (only three)

- `G_p4`: `TIGER_2018_motifgraphsid_G_p4_rq` (P4 single motif, continuous JSD supervision).
- `G_k13`: `TIGER_2018_motifgraphsid_G_k13_rq` (K1,3 single motif).
- `G_c4`: `TIGER_2018_motifgraphsid_G_c4_rq` (C4 single motif).

Reuse exactly the existing Stage2 targets, Stage3 RQ-VAE checkpoints and SID JSON files recorded in `DIAGNOSIS.md`; never retrain Stage2/Stage3 and never change SVD/targets/SIDs.

## Token layout rule (frozen)

For each arm, derive from its complete `item_sids.json` using the existing `stage3_T5Train/data/dataset.py` codec:
`max_sid_token = max(raw_sid + 1)`, `semantic_vocab_size = max_sid_token`, `base_user_token = semantic_vocab_size + 1`, `user_token_max = base_user_token + n_user_tokens - 1`, `eos_token = base_user_token + n_user_tokens`, `vocab_size = eos_token + 1`.
No fixed 791/790, no truncation, no remapping, no cross-arm shared cap. Check all train/valid/test item tokens legal and semantic/user/EOS disjoint; verify SID hash unchanged.

## Execution

Run Stage4 T5 for the three arms only, sequentially through existing `stage4_start` MCP, 4 cards, seed 42, 150 epochs, beam 20, deterministic count-only metrics, preserving all existing config and evaluation protocol. Save each full `test_final.json`, config/layout/hash record, layer hits, and per-sample top-10 hit arrays using existing test-only prediction tool (no training). Report formal dynamic results, deltas vs historical fixed-vocab results, and build a same-protocol RQ2 comparison table using only traceable native dynamic results; mark missing groups as missing.

## Acceptance criteria

1. C1 existing target/SID/checkpoint hashes verified and fixed-vocab non-equivalence documented.
2. C2 token layout test receipt + per-arm layout legality verification (all splits, semantic/user/EOS disjoint, SID unchanged).
3. C3 three native dynamic Stage4 runs completed through MCP; only these three arms run.
4. C4 formal test_final metrics, layer hits, per-sample top10 arrays (same test ID/order), dynamic layouts, deltas vs fixed capture.
5. C5 RQ2 same-protocol table and REPORT.md/RESULTS.json/RUN_LOG.md/RUN_LOG/config hashes committed; issue closure.
