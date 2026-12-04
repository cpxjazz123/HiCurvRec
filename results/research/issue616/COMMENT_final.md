## Issue #616 result: A1 decay-only FAILS gate A; enhancement dominates

- `graphwedge`: `2,441 / 24,772` hits, `R@10=0.098539`.
- vs no-kernel #501 `2,451`: -10.
- vs full dual-kernel #579 `2,610`: -169.
- 2x2: decay-only alone is slightly negative; spherical enhancement gives +169
  marginal hits, so the pair is super-additive (+159 total over #501).
- Stage2 collision `0.037795`; Stage4 `audit_20261204T081250Z` PASS; R2 `r2:genrec/318/`.

Evidence: `results/research/issue616/`.
