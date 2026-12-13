# Issue #1177 - v63 CLCS Stage-2 implementation (no training)

## Candidate tree

`stage2_RQ-VAE/TIGER_2018_graphrecip_v63_clcs_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
`ARM_NAME = TIGER_2018_graphrecip_v63_clcs_rq`; `model/*.py` are byte-identical
to the base.

## Implemented

- `v63_operator.py`: signed Forman weights, normalized Laplacian, Chebyshev
  `K=64`, independent `lam_upper=2.0`, right-singular cell permutation, no-op
  degeneracy rules, and `eta=0`/constant-curvature zero flow.
- `v63_target.py`: frozen Phase-1 target/prefix/SID inputs, reciprocal-forward
  graph, `T_kappa` and `T63`; target identity is hash-bound.
- `v63_wiring.py`: frozen Phase-1 L1/L2, trainable L3/decoder.
- `v63_export.py`: `ExportRQVAE`, `build_item_sids`, cell multiset assertion,
  `g1_check`, manifest write/validate and `reject_plain_get_indices`.
- `tools/stage2_identity/export_check.py`: recognizes `v63_export.py` and
  `v63_wiring`/`v63_export` markers.

## Offline evidence

- `target/target_identity.json`: `T_kappa` moved `1,580`; `T63` moved `72`;
  `rel_norm=0.06066315648259993`; `lambda_max_upper=2.0`.
- `pytest_v63.txt`: `16 passed in 40.33s`, exit 0, over operator, target and
  export suites; full candidate suite `pytest_full.txt`: `80 passed`, exit 0.
- `target_build.txt`: target build exit 0.

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank or postprocess was
run. v62 remains frozen; this issue authorizes no run.
