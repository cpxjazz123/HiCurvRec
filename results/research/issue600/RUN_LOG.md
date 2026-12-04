# Issue #600 run log
`FROZEN`/offline. Inputs: `assets/behavior_graph_2018/forward.npz`, item ids, metadata,
`results/stage0_build_parquet_2018/train.parquet`.
Commands:
`python3.9 results/research/issue600/run_motif_geometry.py ffl`
`python3.9 results/research/issue600/run_motif_geometry.py recip`
Each exit 0; wall 143.9 s. Tests: `3 passed`.
FFL coverage 0.7490 / valid 7432; reciprocal coverage 0.2068 / valid 2052.
No Stage2/3 training was run.
