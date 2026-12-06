# Issue #781 run log — RQ-OPQ (OneSearch)

## Identity

- Repository HEAD for the authorization: `a54ea48ed98374ac850b66ef4bf0ebbf4b3ca3e2`.
- Candidate tree: `stage2_RQ-VAE/reproduce/TIGER_2018_rqopq_rq`, source implementation commit `7a0d90897180`.
- Frozen config: `config/train_config.json`, SHA-256 `b401e967386cdd1768c927137e0018fe2870121d8f87454c2327b49533b3de5a`.
- Alignment evidence: `results/research/issue354/mechanism_evidence/TIGER_2018_rqopq_rq/alignment/7a0d90897180__b401e967386c__arXiv_2509_03236.json` (20/20 behaviours, ALIGNED).
- Stage3 trainer used for the frozen run: `a0780aa6892b694538de2265172e0691fe48cb425c2f2757d4d21c1b1f9ecd96` (commit `1c8d6e2e`), exactly the SHA named by the issue; the newer HEAD trainer was not used for the measured run.

## Stage2

- Dispatch: official `tools/genrec-mcp/server.py::tool_stage2_start` through the four-card L40S Slurm allocation (job 63580989, m3g109); the login node exposes one A100, so the four-rank recipe was run inside the allocation rather than narrowed to one card.
- Run ID: `stage2_0d911a1988e04b3c821864cd552111bf`.
- Result: `results/stage2_RQ-VAE/_runs/stage2_0d911a1988e04b3c821864cd552111bf/TIGER_2018_rqopq_rq/result/`.
- World size 4, batch per rank 4096, 1000 epochs, seed 42, exit code 0.
- SID: 9,922 items, SHA-256 `1af7957df8969192c6136f99f48d621e2d8dda16282e7df2ad57e824b10356d7`.
- Checkpoint: SHA-256 `7af7abb0170cc365b96d1c6eda64d4058b045f4e4f791acf7b97fad90bdb4178`.
- Export manifest: checkpoint rewrite `original_differing_items=40`, `differing_items=0`, `same_l1=1.0`, `same_l3=1.0`.
- Three-code collision: `0.1536988510380971`; distinct trigrams `8,397`; L2 prefixes `4,515`; occupancy `[97, 241, 219]`.
- R orthogonality: `max |R^T R - I| = 3.099e-7`; OPQ center norm 0.
- Layer gate: quantisation error `0.037437`, effective rank `7.688`, collision `0.153699`; no warnings.

## Stage3

- Launch: `stage3_start` with the SID path above; single visible A100, `world_size=1`, train batch 4096, infer batch 512, 150 epochs, seed 42, beam 20.
- Generation: `results/stage3_T5Train/TIGER_2018_rqopq_rq/logs/Amazon_2018_Instruments/Dec-07-2026_02-02-20/`.
- Result: n_eval 24,772; R@5 `0.068020`; R@10 `0.081301`; NDCG@5 `0.059762`; NDCG@10 `0.064012`; 1,183.9 s; trainer SHA `a078…`.
- R@10 is below the reproduction bar `0.0845`; no retrain or seed change (issue and §19g).
- Decode trace: `rank_mismatches=0`; R@10 reproduced exactly. R2 archive `r2:genrec/405/` (six pieces).
