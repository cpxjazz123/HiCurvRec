# Issue #490 run log

## Mode

`FROZEN`: candidate mechanism, dedicated tests and issue evidence only.

## Inputs verified

`train.parquet 813b24be…`, `undirected.npz 21307d05…`, `item_ids.npy d425d664…`,
fragmentation target `results/research/issue482/egofrag_target.npz`
`0c83fcce47f54145199a96260dfdca7b7b7407a63e94e4cae41fe55e363150c8`.

## Gate

`results/research/issue490/gate_weights.npz`
sha256 `bac8b8debb5530a9e848dac7193d2219ee1fc11611dc57afb59667e1ef1146cd`,
digest `8140c14917ad170e70da596189b9dd23ee28d80741bdf540d524593c896fce26`.
Mean over the 9,882 valid nodes exactly `1.0`; range `0.3659–1.6400`;
Pearson `0.012797`, Spearman `0.048397` against degree (both < 0.05).

## Provenance and tests

`PROVENANCE.json`: baseline commit `93a12d15`, changed `graphcoord.py`
(declared target identity only) and `train_rqvae.py`; added `graphgate.py`,
`scripts/ddp_smoke.py`, `tests/test_graphgate.py`.
Full suite `36 passed` (`tests.log`); four-rank gloo smoke
`DDP_OK world=4 loss=1.63094532 coord=0.00846728` (`ddp_smoke.log`).

## Next

Four-rank Stage2, layered record, SID gate, Stage3, Stage4, analysis, R2.

## Engineering fault and fix (before the formal Stage2)

First dispatch `stage2_d69f7f79e9ca4f22a398ee21c47a7c1f` failed on all four ranks
with `FileNotFoundError: .../GeneRec/results/results/research/issue378/graph_coords.npz`.
Cause: `graphcoord.repo_root()` uses the weak three-marker set
(`stage2_RQ-VAE`, `results`, `stage1_GeneEmbedding`) and the snapshot under
`results/stage2_RQ-VAE/_runs/...` sits below a stray `results/results` mirror, so
that function returned `.../GeneRec/results`.  The trainer now resolves the
coordinate target from its own strengthened `REPO_ROOT`
(`stage2_RQ-VAE/baseline` + real `output_2018/sentence_t5.npy`) and passes an
explicit absolute path to `GraphTarget`, with a sha256 check.  Regression test:
`test_the_coordinate_target_is_resolved_from_the_strong_repo_marker`.
Re-dispatched as `stage2_c631534e9ded4166ad6a4038d3ff023c`.

## Stage2 formal run (after the fix)

- run `stage2_c631534e9ded4166ad6a4038d3ff023c`, four ranks, 1024/rank,
  global 4096, 1000 epochs, seed 42.
- SID sha256 `087aaa2ed1a5f47fc90f9458e983d818cadd17f52baed029dcb8151ee1f3cc56`;
  exported collision `0.037089`; occupancy `252/254/256`.
- SID gate `allow=true` with two diagnostics: quant `0.1047` (band max 0.100) and
  effective rank `8.93` (limit 8.0); per §89 these are warnings, not gates.
- Stage3 launched at `20:04:14`.

## Stage3 and closure

- generation `Dec-02-2026_20-05-25`, 150/150 epochs, four ranks, beam 20;
  `R@5=0.07754723074438882`, `R@10=0.09765057322783788` (2,419 hits).
- paired: vs `base_rq` **+326 (+1.316 pp)**, vs R2 163 `-131 (-0.529 pp)`,
  vs R2 123 `-147 (-0.593 pp)`; first failures `12821/7777/1025/730`;
  conditional `L2|L1=0.3493`, `L3|L2=0.7544`.
- Stage4 `PASS/archive_ready=true/issues=[]`; replay 13/13 PASS; R2 six-piece
  `r2:genrec/199/`.
- Outcome: H17 SUPPORTED, H21/H18/H16 REFUTED, H1 INCONCLUSIVE; see `VERDICT.md`.
