Issue #1197 implemented and verified without training.

- New `TIGER_2018_fulldiff_rq` candidate; `model/*.py` 4/4 byte-identical.
- Original behavior graph is used directly for diffusion: 9,922 nodes, 115,364 undirected edges, 9,913 nonzero nodes; no motif filtering or rebuilding.
- Target SHA-256 `6d0ff6a38a4713aac02fb9ffbfeab116cfa571efd669add3d29dfc3cfb14d7b1`, digest `9eb70e7383176e14d9864da4ddc583676f0053a73164f2ee8d2736c1d6d94fd2`.
- Tests: **45 passed in 8.93s**, including dangling/non-cycle edges remaining in the diffusion graph and normalization symmetry.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
