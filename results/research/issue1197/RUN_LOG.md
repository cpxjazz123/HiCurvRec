# Issue #1197 run log (no training)

1. Copied the frozen m4 single-card baseline into `TIGER_2018_fulldiff_rq`, changing only `ARM_NAME` and target wiring.
2. Added `fulldiff.py`; it calls the existing `graphcoord.diffusion_matrix` directly on the original behavior graph and builds the rank-32 target.
3. Built target SHA-256 `6d0ff6a38a4713aac02fb9ffbfeab116cfa571efd669add3d29dfc3cfb14d7b1`; valid nodes 9,913.
4. Ran `python3.9 -m pytest tests -q`: **45 passed in 34.22s**.
5. No training, evaluation, SID export or replay.

6. No-host asset run: 44 passed, 1 skipped in 9.17s.
