# Issue #839 VERDICT

**Premise correction:** v22 did not regress at L2 (collision 0.438218 vs v13's 0.437714, +0.0005;
L2 first-loss 8,270 vs 8,279, −9). The regression is L3 (+198) and full SID (+114) versus v13,
net −90 after L1/L2 gains of −222.

**Root cause:** v13 and v22 differ on m3 only by the balanced-branch score centering
(`u=z/scale` vs `u=(z−q50)/scale`); the 0.008136 Procrustes rotation moves the deep code
boundaries.

**v23:** `z_bal = z − alpha·q50(z)` with the manifold asymmetry. On graphm3 (`alpha=0`) it is
**bitwise v13** (target sha `d9ae3212…`, all arrays equal, Procrustes `2.2e-15`); the wedge
(`alpha=1`) keeps v22's centered branch; m4/recip take the `w=1`/gate-1 tanh branch; ffl takes
`w=1` (kernel max Δ `0.0`, rebuilt target Δ `1.7e-15`). Only graphm3 changes, to the frozen v13
target. The next authorized run should reproduce v13's 2,344; v7's 2,377 is not reachable without
a kernel-family change, and #579 remains the forbidden double kernel.

`56 passed`, 4-rank gloo DDP PASS, red mutation captured; no training started.
