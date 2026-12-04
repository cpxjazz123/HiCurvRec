# Issue #634 diagnosis (DoGSphDualKernelRQ -> graphm3)

## Result
- Stage2 `final_collision=0.076396`; SID gate pass without warnings.
- Stage3 `2,249 / 24,772`, `R@10=0.0907880`; gate B `2,468` **FAIL** by 219.
- vs #488 `-219`; vs #579 `-117`; vs #622 `-8`.
- L3 first-loss drops to `923` (vs #579 `1,319`, #631 `1,183`), but L1 first-loss rises to `12,483` (vs #488 `12,271`, #579 `12,318`) and full-SID is `831` (vs #579 `845`). The shell destroys early-layer survival.

## Interpretation
DoG transfers only the L3 benefit; on graphm3 all-positive curvature, the anti-collapse shell removes too much near-neighbor attraction, so L1/L2 recall falls and the L3 gain cannot compensate. Band-pass sphere reshaping is refuted as a graphm3 gate-B path.
