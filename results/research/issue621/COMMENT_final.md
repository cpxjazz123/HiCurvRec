## Issue #621 result: pair-adaptive alpha PASSES gate A but loses 98 vs #579

- `graphwedge`: `2,512 / 24,772` hits, `R@10=0.101405`.
- vs #579 (alpha=1) `2,610`: -98; vs #619 (static) `2,602`: -90.
- `alpha_pair` is well-behaved: mean `0.9429`, q50 `0.9510`, range `0.0023..1.9815`.
- Stage2 collision `0.035275`; Stage4 `audit_20261204T092113Z` PASS; R2 `r2:genrec/322/`.
- Pair-level adaptive sub-space fusion is rejected for retrieval.

Evidence: `results/research/issue621/`.
