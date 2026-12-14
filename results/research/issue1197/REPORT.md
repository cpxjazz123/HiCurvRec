# Issue #1197 report: whole-graph diffusion baseline (no training)

- Candidate `stage2_RQ-VAE/TIGER_2018_fulldiff_rq`; `model/*.py` 4/4 byte-identical to the m4 single-card baseline.
- Uses the frozen original behavior graph directly: no motif filter, no motif rebuild, no diagonal replacement.
- Original graph: 9,922 nodes, 115,364 undirected edges, 9,913 nonzero nodes, all weights 1.
- Target: `results/research/issue1197/full_graph_coords.npz`; SHA-256 `6d0ff6a38a4713aac02fb9ffbfeab116cfa571efd669add3d29dfc3cfb14d7b1`; digest `9eb70e7383176e14d9864da4ddc583676f0053a73164f2ee8d2736c1d6d94fd2`; valid 9,913.
- Verification: `python3.9 -m pytest tests -q`: **45 passed in 34.22s**.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.

- no-host asset run: 44 passed, 1 skipped in 9.17s (synthetic tests still run).
