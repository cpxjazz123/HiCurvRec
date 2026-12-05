# Issue #644 diagnosis (LayerDecayProdQuantRQ, graphwedge)

## Result
- Learned gates: `beta1=0.596560`, `beta2=-1.582840`, `beta3=-0.192413`; `lambda=1.0`.
- Layer curvatures `c_minus=c_plus`: L1 `0.051590`, L2 `0.013631`, L3 `0.036164`.
- Stage2 `final_collision=0.031748`; Stage3 `2,339 / 24,772`, `R@10=0.0944211`; gate A `2,481` **FAIL** by 142.
- vs #501 `-112`; vs #612 `-172`; vs #579 `-271`.
- L1 first-loss `12,780` (worse), L2 `7,883` (better than #643's `9,401`), L3 `1,018`, full-SID `752`.

## Interpretation
Layer-wise gating works mechanically: L2 is protected relative to #643 (`7,883` vs `9,401`), but L1 curvature `0.0516` still damages macro survival (`12,780`) and total drops to `2,339`. The intended L1/L3 gain from #643 did not transfer once L2 was suppressed; the layer-decay schedule moves the loss rather than removing it.
