# Issue #807 — Stage2 record

## Run identity

- ARM: `TIGER_2018_drqcl_rq`
- Run ID: `stage2_56cdbbd1e2be4f96bb5baf66b662bb96`
- Source commit: `ed665fdb8b277fa973be446042460c59a8f3a35c`
- Source digest (workspace): `82a2ec905119644384ca080e5c4e4aac1b570804bdf392858b9cc375a554e0d4`
- Alignment source digest: `287c692736829cc7be409e4f063170fc7b94c4eff888f5cbadac823657e1202a`
- SID: `results/stage2_RQ-VAE/_runs/stage2_56cdbbd1e2be4f96bb5baf66b662bb96/TIGER_2018_drqcl_rq/result/item_sids.json`
- SID SHA-256: `4490bda3f10390cc1449b1da40b1f4af8277e00e6b9044509cf156030c7e6ad5`
- Completion receipt: `.../result/completion_receipt.json` (`completed`, exit 0, 1000 epochs)

## Mode

- Host exposed one A100-SXM4-40GB; the tree declares `GENREC_SINGLE_GPU`.
- Actual `world_size=1`, `batch_size_per_rank=4096`, `total_batch_size=4096`.
- The receipt's `world_size: 4` field is the frozen recipe constant, not the executed rank count; the executed value is in `train_start` and the native log.

## Layer metrics

| metric | value |
|---|---:|
| items | 9,922 |
| L1 distinct codes | 256 |
| L2 distinct prefixes | 5,890 |
| L3 distinct triples | 9,143 |
| L3 collision | 0.07851239669421484 |
| L3 refinement gain (bits) | 0.9625608832225208 |
| L1 hard ER | 12.589755750951516 |
| L1 positive prefix hit | 0.13155982560955917 |
| L1 negative prefix hit | 0.010449752021568493 |
| H(L1) / H(L2) / H(L3) bits | 7.0711 / 12.1244 / 13.0870 |

`trainer_final_collision = 0.4507155815359807` is the trainer's two-level/L2 collision counter; the Stage3 gate uses the three-code collision `0.0785 < 0.40`.

## Eq. (1) diagnostics (`sigma2 = 1.0`)

| level | used codes | O_pi | K_eff |
|---|---:|---:|---:|
| L1 | 256 | 0.9983575158524667 | 1.0016451863400164 |
| L2 | 256 | 0.9995934544046371 | 1.000406710941905 |
| L3 | 256 | 0.9997603604263902 | 1.0002396970145002 |

## Reload

`results/research/issue807/reload.json`: 9,922 items, `differing_items=0`, raw three-code collision `0.07841161056238666`.
