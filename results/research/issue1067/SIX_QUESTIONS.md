# Six pre-training questions

1. **Target unchanged?** Yes: `issue956/graphrecip_k64_base_coords.npz`, sha `e0bb9189...`; v28 never rebuilds it.
2. **Eval data used in training?** No: graph and target are the frozen Phase-1 artifacts; evaluation is Stage3 only.
3. **Off switch?** `strength=0` returns v26 tokens bitwise; covered by tests.
4. **Capacity?** L3 candidate codes are restricted to codes already present in the same L2 bucket; no new capacity.
5. **Graph protocol?** Frozen undirected `assets/behavior_graph_2018/undirected.npz`; no rebuild.
6. **Equivalent to existing mechanism?** No: v26/v27 change training objectives; v28 is an inference/export L3 calibration with L1/L2 untouched.
