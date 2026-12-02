# Issue #523 contract — fix the #522 readout cold flag and the field gradient sync

## Mode
`FROZEN`. New candidate `stage2_RQ-VAE/TIGER_2018_graphm3_hiercurv2_rq`, a file-for-file
copy of `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` plus the #522 mechanism, with the
two defects fixed. Frozen hyperparameters, launcher, paths, SID export and Stage3 protocol
are framework-owned.

## Confirmed defects in #522 (commit 4c6c366bac)
1. `hier_graph_loss` declared `cold_curvature: bool = True` and the warm training step,
   audit and swap calls omitted it, so the motif readout head was Euclidean for all 1000
   epochs; the graph-side loss could not drive `field`.
2. The gradient all-reduce and clip list covered only `head.parameters()`, so the
   136-parameter `field` (alpha0, w_kappa, alpha3) was updated from per-rank local
   gradients and diverged across the four ranks.

## Fixes
- `cold_curvature` is a mandatory keyword of `hier_graph_loss`; all three warm call sites
  pass `cold_curvature=False`; cold epochs still use the bitwise Euclidean stack.
- `sync_and_clip_external_grads(model, head, field, world_size, clip_norm)` all-reduces
  every head and field gradient and clips the joint norm over model+head+field.
- `field_state_dict` is embedded in `graphcoord_head.pth` (the separate
  `hiercurv_field.pth` is kept); the endpoint four-rank field maximum difference is
  recorded (`field_max_rank_diff`, required 0.0).
- `_rank0_rq_inference` is preserved; per-epoch prefix curvature snapshots are recorded
  from the rank-0 last warm batch.

## Frozen inputs
`results/stage0_build_parquet_2018/train.parquet` (`813b24be...b978790`),
`assets/behavior_graph_2018/undirected.npz` (`21307d05...5d6b3b`),
`item_ids.npy` (`d425d664...15712d`), `motif_tri_coords.npz` (`25cc820c...19c5ca1`),
`motif_tri_ricci.npz` (`d82b20e0...73750e`, digest `a2522332...be9bdfa73`).

## Protocol
Four ranks, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans random_state=42, no
early stop; SID collision gate < 0.40; Stage3 150 epochs / seed 42 / beam 20 / same-run
trace; Stage4 `PASS`, `archive_ready=true`, `issues=[]`; R2 archive.
