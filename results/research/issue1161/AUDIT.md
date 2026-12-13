# Issue #1161 audit - v61 Stage-2 mechanism implementation

## Scope

Implemented `TIGER_2018_graphrecip_v61_l3diff_rq` from the frozen
`euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq` tree. No training,
Stage2/SID/Stage3/Stage4/R2, rerank, or tuning was run.

## Final target (signed-weight repair, issue #1162)

- reciprocal forward graph: 3,578 edges; largest component 1,456;
- `eta=0.7120894225`; Pearson degree confound `0.05196849`, Spearman `0.05125920`;
- `t=0.5000000000`, `lambda_max=2.0`, `lambda_second_largest=2.0`;
- anti-idle: `||T_kappa-T0||/||T0||=0.08148059`, moved fraction `0.15924209`;
- `T0_sha256=bc09e02f...`, `T_kappa_sha256=2e78078b...`, digest `bbb04f2d...`;
- target `.npz` is tracked as explicit small evidence (`.gitignore` exception);
  its SHA is recorded in `target_identity.json` and `source_hashes.txt`.

## Tests

- candidate tree: **80 passed**; 1,456-node reciprocal component Chebyshev vs
  `expm <=1e-10`.
- zero-flow: `eta=0`, all-zero, constant -> `T_kappa=T0`; full 3-column SID
  reproduces Phase 1 in the zero-flow test.
- Stage2 identity: **14 passed**, including v61 adapter discovery and the
  no-silent-fallback regression.
- `model/*.py` 4/4 byte-identical; G1 v60g control `col1=0`, `col2=7,127`.

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training or evaluation; no rerank, no tuning.
