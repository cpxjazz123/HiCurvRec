Fixed in `ad0bfd903`.

- `resolve_test_checkpoint` resolves the shared `HG_Rec_best.pth` on every rank after a DDP barrier; all ranks load the same weights.
- `test_final.json` now records `stage3_checkpoint_sha256`; every prediction line records `checkpoint_sha256`; `_test_shards/rank*.json` records it too.
- The rank0-only merge barrier was removed; the in-test trace merge no longer deadlocks.
- Regression: `results/research/issue369/test_infra_fix.py` (5 tests, including four simulated ranks loading best vs final weights and prediction-line binding). Verified on the DDP4 generation `Dec-01-2026_14-02-05`.
