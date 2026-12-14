Issue #1195 implemented and verified without training.

- New `TIGER_2018_graphm4_cycleweight_rq` candidate; only `ARM_NAME`, target wiring and the new cycle4 modules differ; `model/*.py` 4/4 byte-identical.
- Original-edge 4-cycle participation graph: 113,130 retained edges (from 115,364 original), 9,755 nodes, weights 1..16,259, SHA-256 `361740cc06007bec7198b87267a2c52ab65025c017b718ba539ffa26fb3b5cd6`.
- Rank-32 target SHA-256 `ae5eafa3d90fa8daa8cf98233b684a72ac56aec219c58d56c1a650bfea5121c0`, digest `1160ea717ad1337d1e05868168fe0011cc16dd042c01b2bfc0dc99dc961e1f02`.
- Tests: **39 passed in 6.64s**, including single 4-cycle, dangling edge, shared-edge weight 2, symmetry and host-product identity.
- No training, Stage2/3/4, SID export, evaluation or replay.
