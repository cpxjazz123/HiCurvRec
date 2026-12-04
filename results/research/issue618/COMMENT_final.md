## Issue #618 result: A2 enhance-only FAILS gate A; synergy confirmed

- `graphwedge`: `2,462 / 24,772` hits, `R@10=0.099386`.
- vs no-kernel #501 `2,451`: +11; vs decay-only A1 `2,441`: +21;
  vs full #579 `2,610`: -148.
- 2x2 decomposition: `-10` (hyp) + `+11` (enh) = `+1` single-kernel sum, but the
  dual kernel is `+159`; interaction is strongly super-additive (+158).
- Enhancement alone improves L3/full-SID (956/674) but not L1 (12,531).
- Stage2 collision `0.030034`; Stage4 `audit_20261204T083404Z` PASS; R2 `r2:genrec/319/`.

Evidence: `results/research/issue618/`.
