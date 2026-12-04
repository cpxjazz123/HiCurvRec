# Issue #634 run log

- `FROZEN`; candidate copied from #631 m3 rolescale and given the #633 DoG sphere kernel.
- Target `results/research/issue634/m3_dogsph_coords.npz`; DoG sigmas `0.551320/0.658132/0.805542`, `dog_psi_max=0.200317`, `kernel_sph=[1.000315,1.095225]`.
- `test_dogsph_m3.py` 3 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_c6353ebec5094643be306fc3de70a9bf`, collision `0.0763959`.
- Stage3 `Dec-05-2026_00-25-36`, hits `2,249`, gate B FAIL.
- Stage4 `audit_20261204T133725Z` PASS; R2 `r2:genrec/335/`.
