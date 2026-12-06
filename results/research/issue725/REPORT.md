# Issue #725 report — RecipDualGeometryRQ

## Candidate

`stage2_RQ-VAE/TIGER_2018_recipdualgeom_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq`. Mechanism: two fixed
squared-geodesic experts (`c_-=-0.1`, `c_+=+0.1`) with a learned per-item gate
from the quantized vector.

## Tests

- `41 passed` including dual-distance identities, gate interval/differentiability,
  gate endpoints equal to single-expert losses, both-expert gradient, and five
  source mutations.
- DDP: `DDP_OK world=4 loss=1.87517679 coord=0.90288740 gate=0.443826`.
- Real entry smoke and SID export passed.

## Stage2

Run `stage2_e1b58fc5da064eaf8d2790d77c8b97aa`, 1000/1000, four ranks, seed 42.

| item | value |
|---|---:|
| SID SHA-256 | `c8665c2334ea869d65408b633c25fa62b496904a593168ff17ff2496caaac5c6` |
| L3 collision | 0.0544245 |
| `l1_hard_er` | 6.526536 |
| occupancy | 72 / 253 / 252 |
| gate mean | **0.014078** |
| hyperbolic share | **0.0** |
| neg expert loss | **46.7057** |
| pos expert loss | **0.88747** |

The gate collapsed to the spherical expert from the start: the hyperbolic
expert loss is ~53x larger, so every item chose spherical geometry. The dual
mechanism therefore degenerated to a single spherical expert; this is a mechanism
failure, not a code exception.

## Stage3

Generation `Dec-06-2026_13-07-39`, 150/150 epochs, four ranks, seed 42, beam 20.

| item | value |
|---|---:|
| hits | **2,093 / 24,772** |
| R@10 | **0.0844905539** |
| vs S(recip)=2,402 | **−309** |
| vs calibrated baseline 2,372 | **−279** |
| vs #716 2,115 | **−22** |
| vs #710 2,105 | **−12** |
| vs base_rq 2,093 | **0** |
| vs old #500 2,132 | **−39** |

## Audit and archive

- Stage4 `audit_20261206T021551Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/379/`**, 49 files, six-piece layout.

## Verdict

Negative. The gate collapse is the mechanism's actual behaviour under the frozen
protocol: the spherical expert dominates, so this run is effectively a spherical
single-expert ablation of the dual idea. Record the result without tuning,
rerunning, additional seeds, or ablations. A further recip mechanism is needed
if the campaign continues; this Issue itself is complete and closes as a valid
negative result.
