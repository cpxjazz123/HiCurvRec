# Issue #1122 contract - recip v50 single-card pilot

## Frozen mechanism

Frozen reciprocal graph `A`; `S=D^-1/2 A D^-1/2`, `L=I-S`; 235 zero modes have
weight exactly 1; nonzero modes use `g(lambda)=exp(-t lambda)`,
`t=exp(-kappa_mean)`, `kappa_mean=0.34287735595967994`;
`H_t=U diag(g) U^T`; active top-64 nonzero modes; rank 32.
The target is `results/research/issue1121/target/motif_recip_nonzeroheat_coords.npz`
(SHA `7a469de9...`, digest `2bb1a119...`).

## Stage2

| item | value |
|---|---|
| source | `stage2_RQ-VAE/TIGER_2018_graphrecip_v50_nonzeroheat_rq` |
| implementation lock | `62bbd5d839` |
| epochs | 1000 |
| world size | 1 (single A100-80GB) |
| micro-batch | 1024 |
| grad accumulation | 4 |
| global batch | 4096 |
| seed | 42 |
| KMeans random state | 42 |
| early stop | forbidden |
| repeats | exactly one |

## Stage3

| item | value |
|---|---|
| trainer | `stage3_T5Train/train_HG-Rec.py` |
| epochs | 150 |
| per-rank batch | 1024 |
| seed | 42 |
| beam | 20 |
| count mode | `GENREC_COUNT_ONLY=1` |
| output | `test_final.json.layer_hits` only |
| forbidden | Stage4, R2, replay, multi-seed |

## Acceptance

Main: `full > 2136` positive; `full <= 2136` negative. Report all layer metrics
and Stage2 collision/occupancy. Negative does not stop the Ricci-Diffusion line,
but this issue closes after recording the result and next hypothesis.
