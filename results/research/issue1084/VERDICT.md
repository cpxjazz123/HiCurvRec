# Issue #1084 verdict - COMPLETE

- v36 keeps v26 L1 and replaces the L3 residual loss with an L3-only curvature assignment bias.
- `g=0`/`c=0`: gate 0, no L1 wrapper, no L3 bias, Phase 1 bitwise.
- `g>0`: gate 1, L1 strength 0.1, L3 bias strength 0.1 on layer 2 only.
- L3 bias context is finite (2,052 rows), non-persistent, and absent from `state_dict`.
- 75 tests pass; model 4/4; no training.
