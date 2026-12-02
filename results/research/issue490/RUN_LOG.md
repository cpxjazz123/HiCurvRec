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
