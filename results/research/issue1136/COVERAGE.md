# Issue #1136 structural adjustability and coverage

Protocol `90feba9719fbd52dc37f896fda663fc2b4014359486be085dc2f7ec4c6a769a3`.
Data `train.parquet` SHA-256 `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`.
Split: 60,969 early rows / 28,640 calibration rows / 42,228 validation rows; 24,772 users; no user crosses a split boundary.

| motif | direction | valid nodes | edges | degree>=2 | resolvable nodes | sampled ORC mean | sampled ORC std | near-constant | validation sources | source coverage | validation pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| m3 | undirected | 4,274 | 24,150 | 1.000 | 0.0400 | -0.20015 | 0.12866 | 0.0 | 8,483 | 0.0864 | 42,228 |
| wedge | undirected | 9,548 | 55,265 | 0.9387 | 0.0340 | -0.38029 | 0.11927 | 0.0 | 8,483 | 0.1109 | 42,228 |
| m4 | undirected | 7,441 | 188,142 | 0.9113 | 0.0363 | -0.04882 | 0.09176 | 0.0 | 8,483 | 0.1858 | 42,228 |
| ffl | directed | 3,478 | 22,794 | 0.7576 | 0.0162 | -0.29323 | 0.21837 | 0.0 | 8,483 | 0.0543 | 42,228 |
| recip | undirected | 911 | 1,147 | 0.3315 | 0.0247 | 0.05106 | 0.43922 | 0.0 | 8,483 | 0.0174 | 42,228 |

`resolvable nodes` = fraction of all 9,922 items with at least two computed incident ORC values and non-zero range; it is deliberately conservative because the structural distribution uses a 1,000-edge deterministic sample plus candidate edges. `source coverage` = candidate sources with both positive and negative validation neighbours divided by 8,483 validation sources, before the runtime source cap. `ffl` remains directed: out-neighbour distributions and directed shortest paths, no symmetrisation.
