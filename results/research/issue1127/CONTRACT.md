# Issue #1127 contract - recip v52 nested-gate pilot

## Frozen targets

`Z1=G(GZ)`, `Z2=GZ`, `Z3=Z`, with v51b component gate
`G=(1-beta_C)I+beta_C exp(-t L_C)`; target
`results/research/issue1126/target/motif_recip_nestedgate.npz`,
SHA `04fb320f...`, digest `0b1c9092...`, rank 32, valid 2,052,
beta rows 1,563.

## Run protocol

| item | value |
|---|---|
| source | `stage2_RQ-VAE/TIGER_2018_graphrecip_v52_nestedgate_rq` |
| implementation lock | `afe95f487a` |
| Stage2 | single card, 1000 epochs, micro 1024 x accumulation 4 = global 4096, seed 42 |
| Stage3 | single GPU, 150 epochs, per-rank 1024, seed 42, beam 20, `GENREC_COUNT_ONLY=1` |
| repeats | one complete run; no Stage4/R2/replay/multi-seed |

Main judgment: `full > 2,136` positive; otherwise negative.
Mechanism expectation: L1 `> 11,604`.
