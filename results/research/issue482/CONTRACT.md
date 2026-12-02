# Issue #482 contract — egofrag L1 dual supervision

## Candidate and frozen inputs

| item | value |
|---|---|
| candidate | `stage2_RQ-VAE/TIGER_2018_graphfrag_rq` |
| baseline | `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq` |
| baseline commit | `0e17b4c1abc8a235f0aa4137e795ae7a81288c8a` |
| graph | `assets/behavior_graph_2018/undirected.npz`, sha256 `21307d05...6b3b` |
| item ids | sha256 `d425d664...712d` |
| train parquet | sha256 `813b24be...8790` |
| original GraphCoord target | `results/research/issue378/graph_coords.npz`, sha256 `a386926a...71ef` |

`PROVENANCE.json` records the copied file inventory and mechanism diff. The mechanism adds
`egofrag.py`, the L1 dual return path in `model/layers.py`/`model/model.py`, the training-time
fragmentation head, and the target builder/test. The baseline GraphCoord head, encoder,
decoder, L2/L3 quantizers, Sinkhorn assignment, KMeans seed, collision extension and SID
budget are unchanged.

## Target

For each item `v` with degree `d(v) >= 2`, remove `v` from its 1-hop neighborhood and count
the connected components of the induced neighbor graph. `f_frag(v) = 1 - max_component/d(v)`.
Degree correction is exact-degree z-score after the requested log2-bucket diagnostic; the
log2-bucket z-score alone measured Spearman `-0.0813`, so the exact-degree refinement is
recorded in `egofrag_stats.json`. Masked nodes are degree 0 or 1; their target is zero.

| receipt | value |
|---|---|
| target | `results/research/issue482/egofrag_target.npz` |
| target sha256 | `0c83fcce47f54145199a96260dfdca7b7b7407a63e94e4cae41fe55e363150c8` |
| valid / masked | `9882 / 40` |
| isolated / degree-one | `9 / 31` |
| fragmentation components `m=1 / m>=2` | `31 / 9851` |
| Pearson / Spearman after correction | `-0.002525 / -0.048427` (both < 0.05) |

## Single mechanism path

`L1 dual = e_{k1} + (x - x.detach())` and `frag_head = Linear(32, 1, bias=True)`.
Huber(delta=1.0) is applied only on valid target rows; the weight ramps from 0 at epoch 500
to `0.01` at epoch 1000. The head is optimized with the existing optimizer and receives DDP
gradient averaging. With weight zero the baseline forward/loss path is used unchanged.

## Code acceptance

| check | result |
|---|---|
| candidate tests | `34 passed` |
| same-degree ring vs two-pair cut | `f=0` vs `f=0.5`, both degree 4 |
| isolated / degree-one mask | target mask and zero contribution |
| real target non-popularity | Pearson `-0.002525`, Spearman `-0.048427` |
| L1 gradient route | encoder and `vq_layers[0].embed` nonzero; decoder and L2/L3 codebooks zero |
| zero-weight forward | default and explicit four-tuple outputs equal |
| DDP smoke | `DDP_OK world=4` |
| real entry admission | entry PASS; behavior graph NOT_APPLICABLE |

## Stage2 acceptance

Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42; `frag_loss`/`frag_weight` are
zero through epoch 500 and active afterwards (epoch 501 `frag=0.424582`, `fw=0.00002`;
epoch 1000 `frag=0.424183`, `fw=0.01000`).

| item | value |
|---|---|
| final in-memory collision / occupancy | `0.037996`; L1 247, L2 256, L3 256 |
| final SID sha256 | `b4560d5a280811f196bd49ab841f5fabb704af14ed06d438b52a79c4698b0153` |
| export drift | 109 items; `tokens_match=true` |
| final L3 collision | `0.03789558556742589` |
| P / N / ER | `0.10915549814306474` / `0.0065130296797629396` / `16.759557918525832` |
| SID gate | `allow=true`; quant error `0.1064`; effective rank `9.0396`; two warnings |
| `frag_audit_loss` / swap delta | `0.42135605216026306` / `0.00010117888450622559` |
| encoding change vs R2 163 | L1 `0.9623`, L1+L2 `0.99970`, L1+L2+L3 `1.0`; 0 all-three same |

## Stage3/Stage4

The formal Stage3 generation is `Dec-02-2026_18-06-32`: 150/150 epochs, world 4, seed 42,
beam 20; `test_R@10=0.0988616179557565`, `R@5=0.08009042467301793`, `n_eval=24772`.
Stage4 returned `PASS`, `archive_ready=true`, no issues. It is below the threshold by
`-0.004723074438882605` and below R2 163 by `-0.004077183917326019`. The result is retained
as a negative experiment; no retuning or rerun was performed.
