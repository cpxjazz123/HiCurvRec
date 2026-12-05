# Issue #643 diagnosis (MotifCurvProdQuantRQ, graphwedge)

## Result
- Motif gate: `lambda=1.0`; `c_star_minus=0.318715`, `c_star_plus=0.660948`; clipped bases `c0_minus=c0_plus=0.25`.
- Final: `c_minus=0.25`, `c_plus=0.25`, `delta_minus=0.0`, `delta_plus=0.002957`.
- Stage2 `final_collision=0.040718`; Stage3 `2,324 / 24,772`, `R@10=0.0938156`; gate A `2,481` **FAIL** by 157.
- vs #501 `-127`; vs #612 `-187`; vs #579 `-286`.
- L1 first-loss `11,614` (improves), L2 `9,401` (severely worse), L3 `756`, full-SID `677`.

## Interpretation
The motif-driven initialization works exactly as specified: lambda=1 and both curvatures start at the 0.25 cap instead of #642's 6e-4. That fixes the cold-start, but the resulting geodesic selection badly damages mid-scale L2 (`9,401` vs #501 `8,104`), dropping total to `2,324`. A large uniform product curvature is worse than near-Euclidean; the motif curvature cannot be used at full magnitude as a quantization metric.
