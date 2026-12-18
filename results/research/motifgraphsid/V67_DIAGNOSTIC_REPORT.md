# MotifGraphSID v67 Diagnostic Report - Post-v66 Assignment Collapse and Codebook Geometry

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: saved v41/v54/v60/v64/v66 RQ-VAE checkpoints, exported Stage2 SID JSONs, Stage2
  `training_metrics.jsonl` trajectories, Stage3 result JSONs, frozen 32-d hyperbolic target
  (`sha256 4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`,
  `digest e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), and the
  independent `results/stage0_build_parquet_2018/valid.parquet` reference hierarchy
  (stored under `reference_hierarchy` in the JSON).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Output: `V67_DIAGNOSTIC_ASSIGNMENT_GEOMETRY.json`
  (`sha256 418b8cfc4409dcadf2b0bfa0213a123a3a7f484dbabe15fffa68dbd90053948e`).

## L1 occupancy trajectories (Stage2 training_metrics, eval epochs)

| epoch | v41 L1 distinct / max bucket | v54 L1 distinct / max bucket | v60 L1 distinct / max bucket | v64 L1 distinct / max bucket | v66 L1 distinct / max bucket |
|---:|---:|---:|---:|---:|---:|
| 50 | 25 / 2099 | 26 / 2602 | 26 / 2589 | 26 / 2610 | 26 / 4763 |
| 100 | 29 / 1953 | 26 / 2098 | 26 / 2133 | 26 / 2122 | 30 / 4898 |
| 200 | 44 / 893 | 31 / 1848 | 33 / 1592 | 32 / 1436 | 37 / 4845 |
| 300 | 74 / 553 | 39 / 1558 | 38 / 1475 | 37 / 1115 | 74 / 4833 |
| 500 | 106 / 339 | 48 / 879 | 44 / 1164 | 48 / 1000 | 111 / 4822 |
| 750 | 130 / 341 | 53 / 848 | 49 / 1008 | 50 / 940 | 127 / 4799 |
| 1000 | 138 / 342 | 55 / 834 | 49 / 991 | 52 / 901 | 131 / 4794 |

- v41/v54/v60/v64 all progressively shrink the largest L1 bucket as training proceeds and
  total triple collision `/final distinct` reaches `9590/9263/9191/9199` (`collision
  .033461/.066418/.073675/.072868`).
- v66's largest bucket is already `4763` at epoch 50 and stays `4794` at epoch 1000; its
  final L1 distinct count rises from `26` to `131` mostly by adding rare codes while one
  giant bucket remains (`4794` items, `48.3%` of the catalogue), leaving `raw_unique=8497`
  and `collision=0.143620`.

## L1 codebook geometry split by assigned vs unassigned rows

| metric | v41 | v54 | v60 | v64 | v66 |
|---|---:|---:|---:|---:|---:|
| L1 used / unused rows | 138 / 118 | 55 / 201 | 49 / 207 | 52 / 204 | 131 / 125 |
| used-row norm mean | .2442 | .3697 | .4038 | .3797 | .1543 |
| unused-row norm mean | .0868 | .0933 | .0944 | .0941 | .1679 |
| used/unused norm ratio | **2.814** | **3.963** | **4.276** | **4.034** | **0.919** |
| used-row mean pairwise cos | .2945 | .1674 | .1346 | .1600 | **0.0001** |
| used-vs-unused cross cos | .3778 | .2685 | .2486 | .2597 | -.0080 |
| table SVD effective rank | 7.13 | 8.22 | 7.35 | 7.86 | **29.89** |
| max bucket / usage entropy bits | 342 / 6.63 | 834 / 4.89 | 991 / 4.68 | 901 / 4.82 | 4794 / 2.97 |

- v66's all-row separation objective orthogonalizes all 256 codebook rows (table effrank
  jumps to `29.89`, used-row pairwise cos `0.0001`) and reverses the norm ordering:
  assigned rows become **smaller** than unassigned rows (ratio `0.919`), unlike the
  `2.8-4.3x` larger assigned-row norms in v41/v54/v60/v64.
- L2/L3 active codes stay `256/256` for every arm, but v66's L1 assignment collapse shrinks
  distinct L2 prefixes to `1622` (v54 `3536`, v41 `6568`) and distinct L3 triples to `8497`
  (v54 `9263`, v41 `9590`).

## Encoder and conditional structure

| metric | v41 | v54 | v60 | v64 | v66 |
|---|---:|---:|---:|---:|---:|
| encoder norm mean | .2928 | .4657 | .5049 | .4839 | .3364 |
| encoder centered effrank | **13.34** | 7.14 | 5.80 | 6.59 | 7.51 |
| encoder−quantized L2 mean (`quant_error`) | .0956 | .0943 | .0955 | .0947 | **.1013** |
| encoder−quantized L2 p95 | .1587 | .1557 | .1579 | .1557 | .1697 |
| H(L2\|L1) / H(L3\|L2) bits | 5.707 / .856 | 6.151 / 2.074 | 6.153 / 2.265 | 6.110 / 2.174 | 6.038 / **3.921** |
| L1 groups / mean children | 138 / 47.59 | 55 / 64.29 | 49 / 65.41 | 52 / 66.06 | 131 / **12.38** |
| L2 singleton-L3-child fraction | **.737** | .514 | .509 | .521 | .537 |

- v66 has the lowest encoder norm (`0.336`) among residual variants and the worst quantisation
  error (`0.1013`, warning above `0.100`); its L1 buckets are few large + many tiny groups
  (`mean children 12.38`), which raises `H(L3|L2)` to `3.921 bits` while L2/L3 triples
  remain coarser than v54/v41.
- v41's advantage is not merely higher L1 distinct count: it keeps `used/unused norm ratio
  2.81`, higher used-row cos `.295`, highest encoder centered effrank `13.34`, and L2
  singleton fraction `.737`.

## Stage3 layer-hit transitions and metrics

| arm | R@5 | R@10 | NDCG@5 | NDCG@10 | L1 | L2 | L3 | full | L1 first-loss | L2\|L1 | L3\|L2 | full\|L3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v41 | .084733 | **.106168** | **.071007** | **.077928** | 16048 | 4351 | 3350 | **2630** | 8724 | .2711 | **.7699** | **.7851** |
| v54 | .084127 | .105482 | .070317 | .077184 | 22887 | 5935 | 3406 | 2613 | 1885 | .2593 | .5739 | .7672 |
| v60 | **.084450** | .103827 | .070140 | .076420 | 23128 | 6087 | 3422 | 2572 | 1644 | .2632 | .5622 | .7516 |
| v64 | .083401 | .100436 | .069811 | .075314 | 22911 | 6088 | 3315 | 2488 | 1861 | .2657 | .5445 | .7505 |
| v66 | .081544 | .100880 | .068616 | .074858 | **24085** | **10091** | 3494 | 2499 | **687** | **.4190** | **.3462** | .7152 |

- v66 increases shallow L1/L2 hits massively (`L1 24085`, `L2 10091`, `L2|L1 .4190`) because
  its giant L1 bucket matches many coarse prefixes; deeper conditional survival collapses
  (`L3|L2 .3462`, full hits `2499`) and R@5/R@10/NDCG regress relative to v3/v41/v54.
- This is the opposite of a useful hierarchical representation: the objective must preserve
  **deep conditional refinement** (`L3|L2` and full hits) rather than simply enlarging coarse
  bucket hit rates.

## Stage4 MCP refresh (v66 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v66_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
  (`sha256 393fae8e4e27a51b0952896874e946fb4663d802ee438a40d93ea7c63d22f7f4`).
- validation paired top10: `1485 vs 806` (`candidate_only 806 / baseline_only 127`),
  delta `+2.745pp`, McNemar `p=2.019e-121`, 95% bootstrap CI `[2.503, 2.964]pp`.
- SID layering: candidate L1 `131` distinct / collision `.986797` / entropy `2.969 bits`;
  L2 `1622` / `.836525` / `9.007`; L3 `8497` / `.143620` / `12.928`; baseline v3 L1 `46` /
  `.995364` / `5.100`, L2 `4276` / `.569039`, L3 `9482` / `.044346`.
- SID migration: L1 same_fraction `.057146` (changed `9355`), L2 `.000202` (changed `9920`),
  L3 `0` (changed `9922`).
- Target geometry: effective rank `24.60 vs 25.31`, neighbor overlap@10 `.4694`, valid mask
  agreement `1.0`.

## Findings driving v68

1. **Do not separate all codebook rows**: v66's all-row positive-cosine-squared objective
   orthogonalizes unused/used rows alike (`table effrank 29.89`, used-row cos `0.0001`),
   flips used/unused norm ratio below 1, raises `quant_error` to `.1013`, and fails to
   shrink the giant bucket despite active-code count rising to `131`.
2. **Assignment-coupled active prototype supervision is the missing ingredient**: v41/v54
   preserve moderate used-row cos and larger used-row norms, shrink the largest bucket
   monotonically, and retain deep conditional hits. An objective should touch only active
   L1 rows, use the detached target centroid of each active bucket as the prototype signal,
   and weight active buckets equally (not item-frequency weighted) so rare buckets are
   represented without forcing orthogonal row separation.
3. **Protect deep survival**: the v68 candidate must be judged by Stage3 `L3|L2`/full hits
   and R@10 together with quantizer cleanliness; coarse L1/L2 hit inflation is not progress.
4. **Specification**: `results/research/motifgraphsid/HYPERBOLIC_MECHANISM_v68.md` defines
   the next candidate's math, stop-gradient boundaries, fixed constants, TDD plan, and
   rejection/acceptance comparisons. No candidate tree or formal training is started in v67.
