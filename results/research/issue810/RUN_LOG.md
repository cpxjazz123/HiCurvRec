# Issue #810 run log

| step | command | wall |
|---|---|---|
| build target | `genrec_env_v2/bin/python3.9 results/research/issue810/build_target.py` | 37.4 s |
| diagnosis | `genrec_env_v2/bin/python3.9 results/research/issue810/diagnose.py` | 93.3 s (rerun with v16/#729/v11/v13 field correlations) |
| provenance | `genrec_env_v2/bin/python3.9 results/research/issue810/provenance.py` | 2.8 s (rerun with `baseline_head_sha`/`source_matches_baseline`) |
| red proof | `genrec_env_v2/bin/python3.9 results/research/issue810/red_proof.py` | 3.0 s |
| unit tests | `genrec_env_v2/bin/python3.9 -m pytest stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq/tests -q` | 7.1 s (59 passed) |
| DDP smoke | `genrec_env_v2/bin/python3.9 -m torch.distributed.run --nproc_per_node=4 --master_port=50510 results/research/issue810/ddp_smoke.py` | 9.3 s |

Stage2/Stage3/Stage4: not run (issue forbids). Target sha256 `87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8`.

Final verification pass added the acceptance-required same-degree topology control and the pairwise
v16/#729/v11/v13 field correlations, then reran diagnosis, provenance and the full pytest suite; the
mechanism, target artifact and DDP smoke were unchanged, so their prior receipts remain valid.
