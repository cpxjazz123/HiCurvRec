Issue #1195 implemented and verified without training.

- New `TIGER_2018_graphm4_cycle4_rq` candidate; only `ARM_NAME`, target wiring and the new cycle4 modules differ; `model/*.py` 4/4 byte-identical.
- Original-edge 4-cycle participation graph: 113,130 retained edges (from 115,364 original), 9,755 nodes, weights 1..20,226, SHA-256 `361740cc06007bec7198b87267a2c52ab65025c017b718ba539ffa26fb3b5cd6`.
- Rank-32 target SHA-256 `f960eb07eee5fd5442673d157884986b1eaa30fc3163130af81300244a3b236d`, digest `a415a38b8057abedad9e072165696bc6b27feda337340652be8d67ef2d677056`.
- Tests: **46 passed in 7.19s**, including single 4-cycle, dangling edge, shared-edge weight 2, symmetry and host-product identity.
- No training, Stage2/3/4, SID export, evaluation or replay.
