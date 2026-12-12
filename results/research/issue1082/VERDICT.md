# Issue #1082 verdict - COMPLETE

- v35 combines the v26 L1 prior and pure-manifold L3 residual behind one gate.
- `g=0`/`c=0`: gate 0, L1 not installed, L3 residual 0, Phase-1 bitwise.
- `g>0`: gate 1, L1GraphBiasVQ installed at strength 0.1, L3 residual nonzero.
- K_geo remains positive/bounded/symmetric/zero-diagonal; L1/L2 target bitwise Phase 1.
- 80 tests pass; model 4/4; export round-trip restores the L1 wrapper.
- No training, Stage2/SID/Stage3/Stage4/R2.
