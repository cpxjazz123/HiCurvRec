# Issue #1167 report - v62 prefix-anchored L3 diffusion implementation

## Scope

Implemented the `v62_prefanchor_l3diff` candidate at
`stage2_RQ-VAE/TIGER_2018_graphrecip_v62_prefanchor_rq`, copied from the frozen
`v61` skeleton and the `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`
baseline. `model/*.py` remains byte-identical to the baseline (4/4).

No Stage2/SID/Stage3/Stage4/R2 training or evaluation was run. No Stage3 rerank
or inference postprocess exists in this candidate.

## Target

- Base: audited v61 `T_kappa`; `T0` from
  `results/research/issue956/graphrecip_k64_base_coords.npz`.
- Anchor graph: canonical visible undirected graph
  `assets/behavior_graph_2018/undirected.npz`.
- Anchor rule: smallest degree-mass prefix reaching 80%, degree descending with
  item-id descending tie-break; no threshold scan.
- `|A| = 4281`, `|~A| = 5641`, anchor degree mass `0.8000372733`.
- v61 moved target rows `1580`; tail intersection `155`; tail moved `155`;
  full-table `moved_fraction = 155/9922 = 0.0156218504`;
  `tail_moved_fraction = 155/5641 = 0.0274773976`.
- `tail_relative_target_norm = 0.0556996587` (v62 is tail-only; no anchor row
  moved).
- `T0_sha256=bc09e02f...`; `T_v62_sha256=096046a0...`;
  target digest `000aaac4...`; target `.npz` SHA `a009a63e...`.
- `eta=0.7120894225`; Pearson/Spearman degree confound
  `0.0519684904 / 0.0512591990`, both below `0.3`.

## Export checks

- Anchor rows equal the complete Phase-1 four-code tuple: `0` mismatches.
- Tail L1/L2 equal Phase-1: `0/0` mismatches.
- Full table: `9,922 / 9,922` unique four-code SIDs; `0` collisions.
- L4 collision field: min `768`, max `776`, globally unique with L3.
- Repository `g1_check.py`: `pass=true`, `col1=0`, `col2=0`.
- Export evidence: `results/research/issue1167/export_check/result.json`.

## Tests

- Candidate full suite: **97 passed, 0 failed** (`pytest_v62_all.log`).
- Covered: anchor minimality/tie-break, zero-flow `array_equal`, anchor row
  freezing, tail non-empty, v61 intersection, four-code uniqueness, real export
  G1, model byte identity, and Chebyshev/`expm` bound.
- No training process was started.

## Boundary

`v61` and the existing curvature route remain frozen. This issue is
implementation/offline verification only; it does not authorize a Stage2 run or
a Stage3 launch.
