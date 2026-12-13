# v60g Stage2 result

| field | value |
|---|---|
| run_id | `stage2_82847f81a9c145faa3cc8d207694c74d` |
| status / exit | completed / 0 |
| epochs | 1000 |
| protocol | single card, `world_size=1`, per-rank 1024, accumulation 4, global 4096, seed 42 |
| final collision | 0.075186 |
| final SID | `4df7bdb10c85d29b229a7c7bb9234740ae5c51d2b7d92e2b41d160d9fd48cd53` |
| checkpoint | `de6591daf53e161412dc263231a491dd12410ae07d89f93f813afd3a37e9bbe2` |
| archive binding | `0408792a5dc05401ce6138ad4de3feb661aed7013bb66ab38d8338631de76888` |
| `STAGE2_MANIFEST` | `fd363a7b...`; `.sha256` matches; `stage2_changed=0`; model_files 4/4 |
| export manifest | `same_l1=1.0`, `same_l3=1.0`, `differing_items=0`, `rewritten=false` |
| Phase-1 L1 | **9,922/9,922** |
| collapse | min 0.938041; final 0.962086; no COLLAPSE |

SID layers: L1 unique 248, L2 prefix unique 5,629, L3 trigram unique 9,176,
full 9,922. The layer record is
`results/stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq/stage2_metrics/4df7bdb1...json`.
