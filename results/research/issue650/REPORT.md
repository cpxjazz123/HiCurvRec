# Issue #650 report

## Headline
`TIGER_2018_graphwedge_formangate_rq` — Stage3 `2,442 / 24,772` (`R@10=0.0985790`), gate A `2,481` **FAIL (-39)**.

## Mechanism on the real graph
Forman Q10/Q50/Q90/mean `-503/-109/-26/-184.255`; bridge share `0.9999827`; kernel min/max/mean `1.0/1.2670807/1.1522387`; weight mean `0.6718894` (slightly below #579 `0.6718922`). The gate is almost always on; only the rare closed edges are strictly Euclidean.

## Paired
#501 -9; #647 -136; #579 -168; R2 163 -108; R2 123 -124; base_rq +349.

## Verdict
Zero implementation defects, but no gate-A improvement. Retire the mechanism; return to graphwedge.
