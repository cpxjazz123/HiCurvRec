# Issue #648 report

## Headline
`TIGER_2018_graphm3_overlapdamp_v2_rq` — Stage3 `2,301 / 24,772` (`R@10=0.0928871`); gate B threshold `2,468`, **FAIL (-167 vs #488)**.

## Why this is a mechanism verdict, not an implementation failure
- β=0 target is bit-identical to `graphm3.build_arrays` on the real graph (`raw/coords/mu/sd/valid/item_ids/content_digest`).
- Real kernel audit: `kernel_sph_min 1.000058 <= 1.000063`, max `1.089898 <= 1.094065`, weight mean `1.048225 <= 1.050064`; Jaccard self-loops cleared.
- 54 tests pass; grad_check PASS; 4-rank DDP PASS; Stage4 PASS; R2 `r2:genrec/348/`.

## Decision
The v2 mechanism is implemented correctly but has a negative effect on m3 (`-167` vs #488). Return to graphwedge; no new mechanism is authorized by this issue.
