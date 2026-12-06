# Issue #739 verdict

**PASS.** `TIGER_2018_graphwedge_unified_rq` scored **2,459** hits at 10 (R@10 `0.099265`), strictly above the frozen Euclidean `baseline_ref(graphwedge)=2,451` by **+8** hits (`+0.033 pp`). It remains below the stage-one wedge references #604 (2,611), #579 (2,610), and #647 (2,578), which is expected for the zero-tuned common template.

The kernel was active and frozen: `c=[-0.3187,+0.6222,+0.6610,+0.6451]`, `g=0.4051`, `K∈[0.6669,1.4969]`, mean 1.0287. Stage2 collision 0.0302; 41 tests; 4-rank DDP; Stage4 PASS; R2 385. The Stage3 admission allowed with diagnostic warnings only (quantisation error 0.1131, effective rank 9.04), not hard-gate failures.

Next motif: **graphm4**, threshold `>2,306`.
