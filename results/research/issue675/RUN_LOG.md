# Issue #675 — spherical quantizer run log

- Issue body sha256: `fe1bfd5587832a41555f73c3c80903732ecd4b2811be840654677bcd41796be8`
- `INFRA_MODE = FROZEN`; issue authorizes candidate `model/*.py` changes, not public Infra.
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphm3_sphericalquant_rq`, copied from `graphcoord/TIGER_2018_graphm3_rq`.
- Target unchanged: `results/research/issue488/motif_tri_coords.npz` (sha `25cc820c…`).

## Critical curvature finding

Mean Ollivier–Ricci curvature on a deterministic 4,096-edge sample of the m3 motif graph is **−0.4487002** (4096 edges, seed 42, exact uniform-neighbour ORC). The issue's fixed map `c = clamp(κ̄/(1+κ̄), 0, cmax)` therefore gives **c = 0**. The spherical quantizer is implemented and unit-tested at c>0, but the issue-prescribed production value is c=0, which is the frozen Euclidean quantizer. This makes the expert a no-op by construction; the Stage3 test is still run and recorded.

## Checklist

C1 copy/provenance; C2 c=0 bitwise equivalence; C3 exp/log inverse; C4 geodesic metric/clamp; C5 radius/STE/DDP; C6 mutation tests; C7 Stage2; C8 SID/admission; C9 Stage3 trace; C10 Stage4/R2; C11 report; C12 decision.

## Execution

- ORC: `results/research/issue675/orc_sample.log`; 4096 edges, mean −0.4487002, positive share 0.0097656.
- c=0; R=∞; model uses the frozen `VQLayer` path.
- Tests: 53 pass; 5 spherical mutations; grad check; 4-rank DDP.
- Stage2: `stage2_aabf1a59abf94d37a4866c13ac2e4581`; collision `0.0821407`; SID `5d3f3be7…`.
- Stage3: in progress.

## Execution result

- Stage2 `stage2_aabf1a59…`: collision 0.0821407; SID sha256 5d3f3be7…
- Stage3 `Dec-06-2026_00-37-40`: **2,397 / 24,772** (`R@10 0.0967624738`).
- Stage4 `audit_20261205T134718Z`: PASS, archive_ready, issues=[]; R2 `r2:genrec/360/`.
- The metric exactly meets S(m3)=2,397, but c=0 means the spherical path is the frozen Euclidean quantizer; the pass is not attributable to the spherical mechanism.
