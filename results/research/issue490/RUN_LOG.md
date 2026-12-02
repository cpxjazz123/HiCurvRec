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
