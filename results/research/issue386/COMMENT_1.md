## Issue #386 result — induced roles do not improve GraphCoord

- Target: triangle vertex, induced P4 endpoint/interior, induced 4-star center/leaf counts; log1p; per-degree-bucket standardization; 9,913 valid / 9 isolated; file sha `a1acd655…`, digest `33e9d8d6…`.
- Stage2 `stage2_2855cfd6a9a644259f8b78ecf8857b47`: collision **0.023181**, occupancy 253/256/256, max 124/182/73, global batch 4096; both heads reload-verified.
- Stage3 `Dec-01-2026_17-48-53`: **test_R@10 = 0.09498627482641692**, R@5 0.07633618601647021; actual-beam trace rank_mismatches 0; R2 **167** (five pieces).
- Comparison: GraphCoord 0.102939, #382 0.101728, #384 0.096480, beh 0.103585, base 0.084491, hop2diff 0.079525. Local induced roles did not recover the GraphCoord gap; negative result recorded without tuning.
- Tests: 8 passed (known path/star/triangle roles, target reload, swap isolation, both head/encoder gradients, zero weight); real-data module checks PASS.
