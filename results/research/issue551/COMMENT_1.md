## Issue #551 — zero-hand-change graphm3 migration: target and Stage2

**Mechanism diff vs #550:** 9 lines (motif import `GM3.motif_matrix`, target path/schema/SHA/sidecar
identity). All geometry code and constants are byte-identical; gradcheck and 57 tests pass,
four-rank smoke `DDP_OK world=4`.

**Target** `results/research/issue551/motif_tri_curvdiff2_coords.npz`
sha `e8d152d8e01d6c11e79b326290a528780a3cb286ab0410e7717af8fdde21b345`;
coverage `0.7913727071155009`; `c*=[+0.5917,+0.5433,+0.5109,+0.3813]` (all positive, vs wedge
`[-0.3187,+0.6222,+0.6609,+0.6451]`); isotropic `sd=0.974262`.
Held-out raw: adaptive `0.006968` < c=0 `0.008304` < SVD32 `0.177669`.
Isotropic: c=0 `0.009818` < adaptive `0.078508` < SVD32 `0.177668` (same #550 caveat).

**Stage2** `stage2_526e2029188f4985b056db998bdcb48e`, exit 0, four ranks, 1000 epochs:
collision `0.084660`, occupancy `229/256/256`, max buckets `202/293/104`,
`audit_loss 0.048826`, `audit_swap_delta 6.38e-05`, `l1_hard_er 11.6347`.
SID sha `c1e9c85efc7c14420007cdbdf524cb65b544205c17148b1db920192c3a6359be`. Dispatching Stage3 against the graphm3 baseline `2,468`.
