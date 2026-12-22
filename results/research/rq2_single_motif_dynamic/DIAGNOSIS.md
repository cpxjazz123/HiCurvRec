# Issue #1208 diagnosis: native dynamic-vocab Stage4 for single-motif RQ2 arms

## Scope

Only Stage4 T5 reruns for the three existing continuous-supervision single-motif arms:

| motif | arm | Stage2 run_id | existing SID sha256 | existing Stage3 checkpoint sha256 | existing fixed vocab/EOS |
|---|---|---|---|---:|---:|
| P4 | TIGER_2018_motifgraphsid_G_p4_rq | stage2_1131f438fe5d4588bd1b13e7307bbc3a | 9824d5f9a64a2c7ba4b2b8fe069f26d8874cdcd9f93c3f27686865e9805f39a7 | fb7bc182011ff28fc91eb5406b6ad4f5a959132e52249b945cd265f76f5ddf60 | 791/790 |
| K1,3 | TIGER_2018_motifgraphsid_G_k13_rq | stage2_df8bc58407814a6390748891eed47724 | a7d464cf9354cc1eef6059573a1a5f449256e7488bcdea2cfaedd51773b3ec63 | a87c812915ba4ce40e57b1fb127c2acb0c51b3d81dedc9af100881e6864bc963 | 791/790 |
| C4 | TIGER_2018_motifgraphsid_G_c4_rq | stage2_4aee96989d5c47c59b3668366dcef048 | 5676c2bb91c6bab2bb8bb6135754502367fef6324cd82991b6acfbc405ca0b6c | a0ff8aa9663779684876f25e4c2cd38ca09a9666b193ddf200b93e6c63ab27c1 | 791/790 |

## Evidence for necessity of Stage4 rerun

- Existing fixed-vocab `test_final.json` for all three arms has `stage3_input_config.vocab_size=791`, `eos_token_id=790`, matching the historical fixed protocol (results/research/rq2_continuous/REPORT.md), not native per-SID dynamic layouts.
- Actual SID max raw tokens: P4 max raw col `[250,255,255,782]` (max raw+1 = 783, semantic=783, base_user=784, EOS=785, vocab=786); K1,3 `[253,255,255,774]` (semantic=775, base_user=776, EOS=777, vocab=778); C4 `[254,255,255,774]` (semantic=775, base_user=776, EOS=777, vocab=778).
- Therefore fixed 791/790 is NOT native dynamic equivalent; issue requires re-run only Stage4 for these three arms, reusing existing Stage2 targets, Stage3 checkpoints and SIDs unchanged.

## Checkpoints/constraints

- FROZEN mode: no Stage2/Stage3 retraining, no SVD/target changes, no SID export, no other arms.
- Stage4 uses the existing MCP `stage4_start` (4-card MCP count-only policy), seed 42, 150 epochs, beam 20, deterministic config, unchanged trainer.
- Per-sample top-10 hit arrays for reporting are produced only as diagnostic test-only evaluation with existing `tools/research/rq2_stage3_predictions.py` (no retraining); formal metrics come from `test_final.json`.
- Existing token layout test: `stage3_T5Train/tests/test_dynamic_token_layout.py`; verify all tokens legal and SID unchanged against historical hashes.
