# Issue #646 run log

- `FROZEN`; candidate copied from archived #579 graphwedge; added Jaccard per-edge damping to the actual sphere kernel.
- Target `results/research/issue646/wedge_overlapdamp_coords.npz`; phi `q10/q50/q90/mean = 0/0.010249/0.047170/0.017489`.
- `test_overlapdamp.py` 2 passed; DDP smoke `DDP_OK world=4`.
- Stage2 run `stage2_0cb8bb14f048411ba20159b47d7023a1`, collision `0.0357791`.
- Stage3 `Dec-05-2026_15-15-41`, hits `2,460`, gate A FAIL.
- Stage4 `audit_20261205T042412Z` PASS; R2 `r2:genrec/346/`.
