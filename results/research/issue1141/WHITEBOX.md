# Issue #1141 whitebox

- Exact small graph `(0,1),(0,4),(1,2),(1,3),(2,3)`:
  `F=[-1,1,2,2,3]`, `F_orth=[-2,0,1,1,0]`, scale `0.8`,
  `Fhat=[-2.5,0,1.25,1.25,0]`; cut cost is `exp(clip(z,-3,3))`.
- 6-cycle: `F_orth=0`, uniform curvature, `cut_cost=0`, Phase 1 labels returned
  bitwise.
- `eta=0` and zero curvature return bitwise identity.
- Host graph: 2,052 nodes, 3,578 edges, `rho(cut, degree)=0.051238`,
  clip share `0.029067`, `mean|Fhat|=1`.
- Host Phase 1 SID: `eta=0` and zero-curvature outputs equal the exported SID
  bitwise (test uses the actual `item_sids.json`; target/checkpoint not needed).
- `model/__init__.py`, `model/layers.py`, `model/model.py` byte-identical to the
  copy source; `model/utils.py` differs only by `random_state = 42`.
- `CODEBOOK_SIZE=(256,256,256)`; `CODEBOOK_NUM=3`.
- Only `raw_tokens[:,0]` can change; L2/L3 are not passed to the module.
- Full tree `72 passed`; new module `8 passed`; diagnostic `6.68 s` warm (28.40 s first).
- Moved mean incident Fhat `-0.030727`; top-quartile share `0.696310`; this does not separate the moved set from the degree-matched control.
- No Stage2/SID/Stage3/Stage4/R2/training/tuning.
