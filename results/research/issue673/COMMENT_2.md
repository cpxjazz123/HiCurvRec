## #673 completed — m3 2-simplex expert is a negative result

**Official:** **2,281 / 24,772** hits (`R@10 = 0.0920797675`), vs S(m3)=2,397 → **−116**; vs baseline_ref 2,367 → −86; vs #488 single 2,468 → −187. The face channel did not close the m3 gap.

### Evidence
- Candidate `stage2_RQ-VAE/TIGER_2018_graphm3_simplicialcurv_rq`; `model/*.py` byte-identical.
- λ=0 exact equivalence with `graphm3.build_arrays` (all arrays + digest).
- λ `0.4290848290`, faces `204,756`, motif edges `73,447`, face κ mean `0.5`, spectral difference `9.0996050` (`1.4155060` relative).
- 54 tests pass; 5 mutations detected; gradient check PASS; 4-rank DDP PASS.
- Stage2 `stage2_a13ee202ab724effbfae024526250d29`, collision `0.0287240`, SID `b16e83f2…`.
- Stage3 `Dec-05-2026_23-58-10`, 150 epochs, beam 20, four trace shards, `rank_mismatches=0`.
- Stage4 `audit_20261205T130818Z` **PASS**, `archive_ready=true`, `issues=[]`.
- R2 **`r2:genrec/359/`**.

### Verdict
H1 face-channel lift **REFUTED**; H2 face-channel neutral/harmful **SUPPORTED**; H3 λ=0 exact **RESOLVED**; H4 attribution **SUPPORTED**. Full table: `results/research/issue673/REPORT.md`, `VERDICT.md`.

The issue-defined next step is another **m3** expert with a different structural hypothesis; this result does not authorize moving to another motif.
