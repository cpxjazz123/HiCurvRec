## Issue #550 — defect fixes, wedge target and Stage2

**Fixes implemented** (`curvdiff.py`):
- full-autograd `s=sqrt(|c|.clamp_min(1e-24))`; **no `float(c.detach())`**; `torch.where` only selects;
- complete `exp → Möbius → log` for every branch (no general-two-point shortcut at `|c|≤1e-5`);
- dynamic 4-block RMS scales each step; endpoint **global mean + one isotropic scalar sd** (no per-column z-score).
- `torch.autograd.gradcheck` passes for `block_distance` and the full loss at `c=-0.3,0,±1e-6,+0.3` (max error <1e-5); 50 tests + 6 mutations pass. The detached-gradient mutation is caught by gradcheck.

**Target** `results/research/issue550/motif_wedge_curvdiff_coords.npz` sha `287502766fc879bcc6c5715c9a92f6cc6b9e214df7d6918483f5f9488b648d57`;
coverage `0.9990929248135456`; `c*=[-0.3187,+0.6222,+0.6609,+0.6451]`; isotropic `sd=0.954871`.
Held-out (26,213 pairs): raw log distortion adaptive `0.004835` vs c=0 `0.008128` vs SVD32 `0.047605`;
isotropic adaptive `0.042330` vs c=0 `0.008280` vs SVD32 `0.048697`. The fix makes adaptive beat c=0
in the raw manifold frame; the isotropic Euclidean frame is still c=0-favoured (diagnostic).

**Stage2** `stage2_146647a086b947718b29304efbc852d1`, exit 0, four ranks, 1000 epochs:
collision `0.033763`, occupancy `252/256/256`, max buckets `153/191/82`,
`audit_loss 0.223158`, `audit_swap_delta 4.83e-05`, `l1_hard_er 14.0155`.
SID sha `372bf19fd04d07ec5c4191fd98406c3aee7f7d66a4e6d18a6ce6258feec5d978`. Dispatching Stage3 against the graphwedge bar `2,451`.
