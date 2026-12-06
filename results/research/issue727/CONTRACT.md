# Issue #727 contract — reciprocal overlap-damped curvature kernel v2

## Frozen starting point
- Source tree: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` (`HEAD:a351a565499802f039325ba9c2750a92b46a2fa0` for this tree).
- Candidate: `stage2_RQ-VAE/TIGER_2018_graphrecip_overlapdamp_v2_rq`.
- `model/*.py` are byte-identical to the baseline. The mechanism is target-only.
- Input graph: `assets/behavior_graph_2018/forward.npz`, SHA-256 `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc` (via `graphrecip.FORWARD_SHA256`).
- Item mapping: `assets/behavior_graph_2018/item_ids.npy`, SHA-256 `d425d6649909167cb23dd5434c3af3495aaef59c373fb92a52a6bab8a715712d`.
- Train input: `results/stage0_build_parquet_2018/train.parquet`, SHA-256 as `graphrecip.TRAIN_SHA256`.
- Curvature calibration: `results/research/issue600/motif_recip_curvdiff_coords.npz` SHA-256 `cebfe0d2a2fd7d6a4c80ff5e0b70198c24db85980bc9277f71ea73bb3e141356`; audit `results/research/issue600/curvdiff_stats_recip.json` SHA-256 `da2128e21894c1aecf2e0b00eb07679435d56e803f3f2a806eb265fc6eff9f30`.

## Mechanism
For the reciprocal adjacency `A = B ⊙ Bᵀ` (zero diagonal):

- four-block product-manifold curvature `c ∈ R^4`, block scales, fitted by `curvdiff` (no graph curvature, Forman/Ollivier/degree initialization);
- relative distortion gain `g = max(0, (D_svd32 − D_adaptive)/D_svd32)` from the held-out audit;
- `β₋ = min(0.8, 2 max(0, −c))`, `β₊ = g max(0, c)`;
- `K_hyp` is the two-scale negative-curvature kernel; `K_sph` is the two-scale spherical kernel damped by `1 − φ(u,v)`, where `φ` is the endpoint-neighbourhood Jaccard overlap after removing self-loops;
- the edge weight is `A ⊙ K_hyp ⊙ K_sph`; the modulated adjacency is fed through the explicit zero-diagonal diffusion and rank-32 SVD used by `graphrecip`;
- `c=0` gives both kernels exactly one and restores `graphrecip.build_arrays` bit-for-bit.

## Frozen training
Four ranks, `world_size=4`, 1024/rank, global 4096, 1000 epochs, seed 42, KMeans `random_state=42`; Stage3 frozen 150/beam 20. One formal run only; no ablation, seed sweep, or replay.
