# Issue #490 diagnosis

## Observation

Three training-time structural interventions have now been measured on the same
protocol: #479 and #480 (init-only) and #482/#485 (new codebook-gradient
destinations).  Every one of them lost Recall@10 relative to R2 163:

| candidate | intervention | R@10 | occupancy L1/L2/L3 |
|---|---|---:|---|
| R2 163 | plain diffusion on `q1+q2+q3` | `0.10293880187308252` | 247–250 / 256 / 256 |
| #479 `graphhub` | L2 init replacement | `0.1013240756` | — |
| #480 `graphbone` | L1 init replacement | `0.0983368319` | — |
| #482 `graphfrag` | L1 dual fragmentation readout | `0.0988616180` | 247 / 256 / 256 |
| #485 `graphsq` | L2 dual 4-ring readout | `0.08473276279670595` | 72 / 249 / 256 |

The one thing none of them tried is the mildest possible use of the structural
role: keep every artifact and every gradient destination of the baseline, and use
the role only to choose *how much* each item contributes to the same loss.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | Bridge/high-fragmentation items inject noise into the encoder; down-weighting them helps. | the issue's premise; #482 measured high L1 hard ER alongside fragmentation | UNTESTED |
| H2 | The structural role has no usable signal at any entry point. | #479/#480/#482/#485 all lost recall | INCONCLUSIVE (each also changed routing) |
| H3 | Any structural term costs recall because the plain diffusion target already uses the capacity. | #485's L1 collapse / #482's L2 first-failure rise | UNTESTED for the gating route |
| H4 | The gate is a popularity proxy. | `graphgate_stats.json`: Pearson `0.012797`, Spearman `0.048397` | REFUTED |
| H5 | The gate's effect is a loss-scale artefact. | mean over valid nodes is exactly 1.0 and `alpha=0` reproduces the baseline loss | REFUTED |

## Root-cause evidence used

- `results/research/issue485/VERDICT.md`: the L2 target did align (0.289 → 0.946)
  but the allocation collapsed; so routing, not signal, dominated there.
- `results/research/issue482/VERDICT.md`: L1 first failures improved (12,231 vs
  12,318) while recall fell, again a routing/allocation pattern.
- `results/research/issue482/egofrag_stats.json`: fragmentation spread
  (`0.0–0.96`), mean `1.0` z-score reference, exact-degree standardisation.
- `results/research/issue490/graphgate_stats.json`: gate quantiles
  `0.366 / 0.811 / 0.969 / 1.173 / 1.640` (min/q25/median/q75/max), mean `1.0`.

## Six pre-training answers

1. **Specific problem**: the previous candidate losses could come from routing
   structure into code identity; the remaining untested route is a pure
   sample-weighting of the existing target.
2. **Evidence**: #482/#485 changed routing and lost recall while their structural
   measurements improved; the target itself is verified meaningful.
3. **Mechanism action**: high-fragmentation (bridge-like) items get down-weighted,
   low-fragmentation (community-internal) items up-weighted, with the mean fixed
   at one so the loss scale and the gradient budget are unchanged.
4. **Substantive difference**: no new head, no new gradient destination, no
   occupancy mechanism; only the per-sample reduction changes.
5. **Resolution metric**: Stage3 `test_R@10` against `base_rq`, R2 163 and R2 123,
   plus the L1/L2/L3 decomposition, conditional survival, occupancy and the
   coordinate audit.
6. **Knowledge if negative**: closes the last mild route — if pure reweighting
   also loses recall, the remaining explanation is that the plain diffusion target
   already saturates the encoder and any structural modulation is harmful.

## What remains uncertain

Whether the gate's effect survives the 500-epoch ramp (it only acts after epoch
500) and whether the 31 degree-one fallbacks distort the high-degree end.  Both are
recorded in the audit; a null result must state which.
