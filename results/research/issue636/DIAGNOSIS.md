# Issue #636 diagnosis (RankGatedDualAxisRQ, graphwedge)

## Result
- Gate: `rho0=0.919170`, `rho*=0.955869`, `g_rank=0.454021`, `g_dist=0.405094`, `lambda=1.0`, `active_axes=curv_only`.
- Target arrays are bit-identical to #579 (`sha256 c41e1cd7...`): no rotation, native curvature axes preserved.
- Stage2 `final_collision=0.038400`; Stage3 `2,482 / 24,772`, `R@10=0.1001938`; gate A `2,481` **PASS** by 1.
- vs #501 `+31`; vs #612 `-29`; vs #579 `-128`; vs #604 `-129`.
- L1 first-loss `12,168`, L2 `8,069`, L3 `1,254`, full-SID `799`.

## Interpretation
The no-rotation path is implemented and λ=1 selects the curvature-only head, so this run is the native-axis curvature branch. It clears gate A, but the Stage2 SID (`collision 0.0384`) differs from the archived #579 run (`0.0366`), so the trainer wiring changes did not reproduce #579 bit-for-bit despite identical target arrays. The gap (`-128`) is therefore a training/export-pipeline discrepancy, not a target-rotation effect; the dual-axis gate itself is correct.
