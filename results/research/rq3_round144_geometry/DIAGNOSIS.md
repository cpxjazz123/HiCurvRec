# Round 144 Diagnosis — scale-free multigranularity relation order

## Evidence from round 143
- Formal Stage3 R@10 ordering was B > C > A > D (`0.1020103 > 0.1004763 > 0.0996286 > 0.0963992`), failing both required D-first orderings.
- D had the strongest paired validation target top10 gain vs v3 (`+2.232pp`, p=1.86e-82, CI [1.997, 2.462]), yet the lowest Stage3 R@10; target ranking quality did not transfer through Stage2 SID/Stage3.
- C/D raw-distance relation loss did not improve in round 143: C `1.2957 -> 1.3250`, D `1.2957 -> 1.3042`; the isotropic tangent penalty drove effective rank near 32 (B 31.95, C 31.12, D 31.72) but did not make the relation-order objective decrease.
- Fixed A reused without retraining: `TIGER_2018_motifgraphsid_rq3mg_A_rq`, Stage2 run_id `stage2_56d6cc2e81b9478e8c6f2a591f14d5ff`, SID sha256 `6d4698285c6298c34a1d23407465d479ebf23139d2ffff5440df3948a5c69d3c`, R@10 `0.0996286`; evidence `results/research/rq3_multigranularity_exp3/STAGE3_RESULTS.json`.

## Round 144 hypothesis and pretraining checks
1. Is the change isolated to MotifGraphSID? Yes: only target relation loss changes; candidate trees copy v3 and bind frozen round144 targets.
2. Does it preserve the fixed four group definitions? Yes: A fixed baseline reused; B hyperbolic ranking only; C Euclidean ranking + train-only relation; D hyperbolic ranking + train-only relation.
3. Does it keep geometry/model/quantizer/training configuration fixed? Yes: 4 GPU, 1000 epochs, seed 42, batch 4096/rank/global 16384; Stage3 150 epochs, beam 20, deterministic; no SID prefix/collision rewrite by geometry.
4. Are relation labels leakage-free? Yes: pools come only from train.parquet via `results/research/rq2_multigranularity_geometry/relation_supervision_pools.npz`; valid/test hierarchies are evaluation only.
5. Is the loss mathematically well-defined and scale-free? Yes: `softplus(log((d_fine+eps)/(d_coarse+eps))) + softplus(log((d_coarse+eps)/(d_inter+eps)))`, `eps=1e-6`, nonnegative distances; B does not use it.
6. What observables falsify the hypothesis? Target relation loss fails to decrease, D Stage3 R@10 fails to exceed B/C/A, or Stage4 validation paired gain does not transfer; any outcome is reported without re-running the same seed.

## Predicted outcome
If scale-free log-ratio supervision makes the relation objective actually optimize, C/D target relation loss should decrease and D should preserve its hyperbolic validation advantage through RQ-VAE/Stage3; the required ordering is D > C > B > A or D > B > C > A.
