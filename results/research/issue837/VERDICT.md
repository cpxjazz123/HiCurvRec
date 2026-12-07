# Issue #837 VERDICT

**Alpha=0 port confirmed.** graphm3's all-positive curvatures give `alpha=0`, anisotropy
`0.15380 < 0.265` (`w=0`), gate `0`; the v22 port runs the v20 balanced branch with the signed
local weights. No constant was tuned, no motif branch/lookup/double kernel.

- Target sha `228f3bf4…`, valid `7,852`, edges `146,894`; kernel `[0.697569, 1.169425]`,
  mean `0.987123`, enhanced share `0.49999`.
- vs v13: Procrustes **0.008136**, effective rank `31.345` vs `31.343`, top-5 deltas `≤2.8e-4`
  → the migration is a near-isometric continuation of v13.
- vs v7: `0.148058`; vs #579: `0.406003` → the #579 edge assignment is not reproduced.
- Tests `56 passed`, 4-rank gloo DDP PASS (finite/nonzero), red mutation (forced wedge regime)
  captured; `model/*.py` byte-identical; no training started.
