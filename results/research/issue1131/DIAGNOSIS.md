# Issue #1131 diagnosis

v53 was negative: full 1,725, L1 8,589, L2 2,521, L3 2,159; L2/L3 reset to
Phase 1 Z did not recover L2. v51b used the symmetric normalized Laplacian
(`sqrt(d)` zero mode), so its component mean was not invariant. v54 tests a
combinatorial Laplacian (`L=D-A`) whose zero mode is uniform `1`; the target
keeps the component mean exactly and may improve L1/full. This run measures that
hypothesis once; no tuning or repeat seed.

## Outcome

v54 full `2,013`, L1 `10,605`, L2 `3,286`, L3 `2,588`; it improves over v52
and v53 on every layer and both conditional ratios, but remains below Phase 1
(full `2,136`, L1 `11,604`). The uniform zero-mode anchor is directionally
useful but not sufficient alone. H2 is rejected under the pre-registered rule.
