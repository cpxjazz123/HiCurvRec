# Issue #1136 relative ORC prior screening

Protocol `90feba9719fbd52dc37f896fda663fc2b4014359486be085dc2f7ec4c6a769a3`; train `813b24bee6dd0288b65cf0a17ee7febc76edd0721a41fd82ab4b85160b978790`.

| motif | direction | valid nodes | edges | degree>=2 | resolvable | sampled ORC std | sources | pairs | raw [95% CI] | ORC [95% CI] | shuffle q95 | conclusion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| m3 | undirected | 4274 | 24150 | 1.000 | 0.040 | 0.128663 | 20 | 111 | 0.324324 [0.0556,0.5758] | 0.400000 [0.2580,0.5570] | 0.531773 | **NO_EVIDENCE** |
| wedge | undirected | 9548 | 55265 | 0.939 | 0.034 | 0.119267 | 20 | 116 | 0.513274 [0.3386,0.7604] | 0.586207 [0.4455,0.7834] | 0.621121 | **NO_EVIDENCE** |
| m4 | undirected | 7441 | 188142 | 0.911 | 0.036 | 0.091762 | 20 | 464 | 0.000000 [0.0000,0.0000] | 0.454741 [0.3140,0.5906] | 0.603879 | **NO_EVIDENCE** |
| ffl | directed | 3478 | 22794 | 0.758 | 0.016 | 0.218374 | 9 | 36 | 0.608696 [0.2222,0.8333] | 0.638889 [0.3889,0.8182] | 0.694444 | **COVERAGE_INSUFFICIENT** |
| recip | undirected | 911 | 1147 | 0.332 | 0.025 | 0.439223 | 20 | 339 | null null | 0.481818 [0.3933,0.5512] | 0.585428 | **NO_EVIDENCE** |
