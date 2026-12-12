# Issue #1125 contract - recip v51b single-card pilot

## Frozen target / operator

`v_C=D_C^{1/2}1/sqrt(V_C)`, `P0=v v^T`,
`beta_C=mean|kappa_C|/(1+mean|kappa_C|)`,
`t=exp(-kappa_mean)`, `Z'=(1-beta)Z+beta exp(-t L_C)Z`.
Target `results/research/issue1123b/target/motif_recip_zeromode_coords.npz`,
SHA `a89e8ef2...`, digest `4e7792ee...`, rank 32, valid 2,052.

## Stage2 / Stage3

| item | value |
|---|---|
| source | `stage2_RQ-VAE/TIGER_2018_graphrecip_v51b_zeromode_rq` |
| implementation lock | `7273912cb1` |
| Stage2 | single card, 1000 epochs, micro 1024 x accumulation 4 = global 4096, seed 42 |
| Stage3 | single GPU, 150 epochs, per-rank 1024, seed 42, beam 20, `GENREC_COUNT_ONLY=1` |
| repeats | one complete run; no Stage4/R2/replay/multi-seed |

Main judgment: `full > 2,136` positive; `full <= 2,136` negative.
Mechanism expectation: L1 `> 11,604`.
