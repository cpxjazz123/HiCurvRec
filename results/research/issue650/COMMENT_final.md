## #650 closed: Forman gate misses gate A (-39)

- Mechanism implemented: per-edge enhanced Forman `F=4-d_u-d_v+3t`, `s=1[F<=0]`; closed edges are strictly Euclidean, bridge-like edges keep the #647 two-scale gain.
- Forman Q10/Q50/Q90/mean `-503/-109/-26/-184.255`; bridge share `0.9999827`; kernel min/max/mean `1.0/1.2670807/1.1522387`; weight mean `0.6718894 <= #579 0.6718922`.
- 48 tests pass; grad_check PASS; 4-rank DDP PASS.
- Stage2 `stage2_e57410f357644aafb6c488a2bb3e8b75`: collision `0.0393066`; l1_hard_er `20.7474`.
- Stage3 `Dec-05-2026_16-52-05`: **2,442 / 24,772 (R@10 0.0985790)**; gate A `2,481` → **FAIL (-39)**.
- Paired: #501 -9, #647 -136, #579 -168, R2 163 -108, R2 123 -124, base_rq +349.
- Stage4 PASS, archive_ready true; R2 `r2:genrec/349/`.
- Verdict: implementation correct, no gate-A gain; retire FormanGatedCurvKernelRQ, return to graphwedge. Evidence `results/research/issue650/`; commit `c9baaa7c0`.
