# Issue #647 diagnosis

## Failure phenomenon
#646 `TIGER_2018_graphwedge_overlapdamp_rq` scored 2,460 hits, 150 below #579 (2,610), despite `mean phi=0.0175`. Its `kernel_sph_min` rose from 1.034806 (#579) to 1.044351 and `kernel_weight_mean` from 0.671892 to 0.678300 — damping made the spherical kernel larger.

## Candidate root causes
- H1: `riccikernel.py` bypassed `_kernel_pair(..., lower_one=True)`, dropping the fine-scale term and using only `exp(-D^2/(2 sigma_c^2))`; because `sigma_f < sigma_c`, the single coarse kernel exceeds the two-scale mix, so the `(1-phi)` factor is insufficient to damp.
- H2: `_jaccard_phi` used the input matrix without clearing self-loops; any diagonal entry contaminates neighbor sets.
- H3: target/identity metadata still referenced issue579 and did not bind the candidate's own target, making the audit non-reproducible.
- Null: the Stage3 loss is noise/implementation is correct and the mechanism conclusion stands.

## Evidence
- #646 identity: `kernel_sph_min=1.0443505271924955`, `kernel_weight_mean=0.6782998395195765`.
- #579 identity: `kernel_sph_min=1.0348063496194642`, `kernel_weight_mean=0.6718922083154647`.
- Code audit: `_kernel_pair(..., lower_one=True)` was unused in `kernel_adjacency`; the production line used only the coarse sigma.
- Jaccard distribution: q10/q50/q90/mean = 0/0.010249/0.047170/0.017489, so damping is small but nonzero.

## Low-cost validation
Rebuilt the target with `_sph_kernel = 1 + beta*(1-phi)*g_two_scale` and self-loop clearing. New identity: `kernel_sph_min=1.033340819109171`, `kernel_sph_mean=1.1495657029521325`, `kernel_weight_mean=0.6705477997495537`, all at or below #579. Phi distribution unchanged, confirming the difference is the kernel formula, not the graph.

## Still uncertain
Whether restoring the two-scale basis and damping is sufficient for gate A (>=2,481). That requires the frozen Stage2/Stage3 run.
