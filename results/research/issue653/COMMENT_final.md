## #653 complete: frozen graphm3 baseline range 2,237–2,367

- R-1: 2,367 hits (R@10 0.0955514), SID `f7f706db…`, collision 0.0682322; R2 `r2:genrec/350/`.
- R-2: 2,237 hits (0.0903036), SID `ab38a288…`, collision 0.0751865; R2 `r2:genrec/351/`.
- R-3: 2,300 hits (0.0928468), SID `31197a52…`, collision 0.0743802; R2 `r2:genrec/352/`.
- #488: 2,468.
- **Range = 2,237–2,367**. Minimum is **2,237**; including #488 does not change it.
- **Gate B new requirement = 2,237**, but the scheduled prompt is **not** updated yet; it still gates on `>=2,468` until the owner confirms this value.
- All three Stage4 audits PASS; paired vs #488: -101/-231/-168.
- Production source hashes match R2 197; only `tests/test_graphm3.py` differs (changed in `1165c4ed2`, not imported by training). Target SHA `25cc82…` unchanged.
- Evidence `results/research/issue653/`; commit `0a24bdc44`.
