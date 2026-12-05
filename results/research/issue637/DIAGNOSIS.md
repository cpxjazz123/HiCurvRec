# Issue #637 diagnosis (RankGatedDualAxisRQ -> graphm3)

## Result
- Gate: `rho0=0.971700`, `rho*=0.969347` -> `g_rank=0.0`, `g_dist=0.160922`, `lambda=0.0`, `active_axes=euc_only`.
- The emitted target is bit-identical to #488 `motif_tri_coords.npz` (`sha256 25cc820c...`).
- Stage2 `final_collision=0.076094`; Stage3 `2,315 / 24,772`, `R@10=0.0934523`; gate B `2,468` **FAIL** by 153.
- vs #488 `-153`; vs #579 `-51`; vs #622 `+58`.
- L1 first-loss `12,379`, L2 `8,148`, L3 `1,118`, full-SID `812`.

## Interpretation
The gate is correct and the target file is exactly the frozen #488 Euclidean target, yet the trained SID and Stage3 recall do not reproduce #488. The λ=0 branch is therefore not bit-equivalent end-to-end: the candidate trainer/provenance differs from the #488 run even when the loss target is identical. The failure is in the training pipeline, not in the fusion target or gate.
