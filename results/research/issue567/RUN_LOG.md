# Issue #567 run log — MultiScaleCurvKernelRQ

## Mode

`FROZEN`: the issue authorizes the candidate mechanism and dedicated tests.
The candidate is a copy of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`;
the model, `graphcoord.py`, `graphcoord_reference.py`, and `graphwedge.py` stay
byte-identical.

## Inputs

| asset | sha256 |
|---|---|
| `results/stage0_build_parquet_2018/train.parquet` | `813b24be...b978790` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d05...5d6b3b` |
| `assets/behavior_graph_2018/item_ids.npy` | `d425d664...15712d` |
| `results/research/issue567/motif_wedge_curvdiff_coords.npz` | `287502766f...648d57` |
| `results/research/issue567/curvkernel_coords.npz` | `ce26878323f66f654d2652377501523321895d932c291f7a6fa831262e9f6058` |

Calibration: `c* = [-0.31871453, 0.62221783, 0.66094804, 0.64508620]`,
`tau = 0.66094804`, `sigma = 5.23776961`; kernel weights `min 0.22303728`,
`max 0.98026522`, `mean 0.64838658` over 230,728 motif edges; 9,913 valid nodes.

## Implementation checks

- Zero-curvature kernel weights are exactly one.
- Zero-curvature adjacency reproduces #501 target rows exactly.
- Target identity binds the target SHA256 and calibration SHA256.
- `graphcoord.py` / `graphwedge.py` / `model/` byte-identical to #501.
- Full suite: 43 passed.
- Four-rank gloo smoke: `DDP_OK world=4 loss=1.63077152 coord=0.00829349 token_consistent=True`.
- `PROVENANCE.json`: baseline commit `6134a9883`; target/calibration hashes bound.

## Stage2

- run id: `stage2_57b970aa3a534d4daa932b99212aa0af`
- four cards, `world_size=4`, 1024/rank, global 4096, 1000 epochs, seed 42
- exit `0`; SID SHA256
  `3859fdc041ef776b3be5da6697a7dc743b3b0bfa1dbd121ccf61923eabf6bb95`
- final occupancy `[252, 256, 256]`; raw unique `9,542 / 9,922`

## Gate

**PASS**. Existing SID gate returned `allow=true`:

| quantity | value |
|---|---:|
| collision | `0.03829873009473894` |
| quant_error | `0.13373932764429738` |
| effective_rank | `11.739725839462576` |
| warnings | quant_error above 0.100; effective_rank above 8.0 |

Record: `results/stage2_RQ-VAE/TIGER_2018_graphwedge_curvkernel_rq/stage2_metrics/3859fdc041ef776b3be5da6697a7dc743b3b0bfa1dbd121ccf61923eabf6bb95.json`.
Stage3 proceeds because the hard collision condition is satisfied.

## Stage3

- generation: `results/stage3_T5Train/TIGER_2018_graphwedge_curvkernel_rq/logs/Amazon_2018_Instruments/Dec-03-2026_23-28-32`
- four cards, 150 epochs, seed 42, beam 20, same-run decode trace
- `n_eval=24,772`; hits `2,470`; Recall@10 `0.09970934926529954`;
  Recall@5 `0.07879864362990473`; nDCG@10 `0.07310965428495116`

## Stage4

`PASS`; `archive_ready=true`; `issues=[]`.
Report: `results/research/stage4/audits/audit_20261203T123824Z.json`.

## R2

Uploaded six pieces to `r2:genrec/253/`; ledger entry `253` records all file
SHA256 values. `decode_trace.npz`, `decode_trace_table.csv`, `recall.json`,
`item_sids.json`, `rqvae_best.pth`, and the complete Stage2 source archive are
present.

## Phase-A gate

**FAIL by 11 hits.** Candidate hits `2,470 < 2,481` (target = #501 2,451 +
30). Paired differences: #501 `+19`, #550 `+17`, base_rq `+377`, R2 163 `-80`,
R2 123 `-96`. Stage3/4/R2 are complete; the phase-A recall gate is not met.
No retry, seed, ablation, or reference retraining was performed.
