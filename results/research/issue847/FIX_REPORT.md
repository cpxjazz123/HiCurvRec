# Issue #847 FIX_REPORT — graphffl v23 alpha-blended local weights

## 1. Defect and fix

`geokernel_v23_ffl.py::score()` kept the v20 signed local block weights
(`w = c/Σ|c|`) and missed the v23 manifold blend. The exact diff is `FIX.diff`
(2 hunks, 24 lines):

```python
-    w=signed_block_weights(c)
+    w_signed=signed_block_weights(c)
+    w_unsigned=np.abs(c)/(np.abs(c).sum()+1e-30)
+    w=(1.0-alpha)*w_signed+alpha*w_unsigned
     s_local=(w.reshape(1,-1)*(1.0-r)).sum(axis=1)
```

plus the identity field `"local_weight_rule":"w=(1-alpha)*c/Σ|c|+alpha*|c|/Σ|c|"`.

- fixed file SHA-256: `524e3af30bbb3eb6c68574402acb21b106f02d7240cc76fcb7abeb4c23f7a7f6`.
- `model/*.py` 4/4 byte-identical to `stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq/model/*.py`.

## 2. Target invariance

graphffl has `alpha = 0`, so the fix is numerically inert there. The rebuilt target
`results/research/issue846/graphffl_geokernel_v23_coords.npz` keeps sha
`e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd`, identical to v20 #826 / v9
#774; `target_identity.json`/identity are self-consistent and now record the blend rule.

## 3. Mixed-curvature regression

New test `test_mixed_curvature_matches_v23_m3_kernel` with `c=[-0.12,0.55,0.48,0.37]`
(0 < alpha < 1):

- `ffl.score(b,s,c) == m3.score(b,s,c)` exactly (max diff `0.0`);
- with one common curvature reference norm (the per-motif `CURVATURE_REFERENCE_NORM` is a
  calibration binding, not a formula constant) `ffl.kernel_value == m3.kernel_value` with max
  diff `0.0 < 1e-12`.

## 4. Verification

- `58 passed` (ffl v23 tree, including the new regression).
- 4-rank gloo DDP smoke PASS (`world_size=4`, finite/nonzero grad).
- Zero curvature `K≡1`, directed adjacency zero-diagonal/asymmetric, no training started.
