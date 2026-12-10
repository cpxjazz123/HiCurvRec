Issue #1036 U1b **PASS**; closing.

- Corrected attribution recorded in `cancellation_proof.json`: the #1035 identity was caused by the motif builders binaryising the graph (`triangle_adjacency`, `wedge_adjacency`, `square_motif_adjacency` set all weights to 1), not by degree-normalisation cancellation.
- Kernel now applied to the normalised operator from Phase 1: `S' = D_p S D_p`, then `G' = S' + 0.5 S'^2`, zero diagonal, SVD32, standardize.
- All 5 targets active: Procrustes vs Phase 1 0.0533–1.0336, `S` delta nnz 136,034–230,728, `content_digest` differs; `p ∈ [0.59, 1.69]`, `K > 0` finite.
- `c=0` and `gamma=0` are bitwise equal to the frozen Phase 1 builder; `model/*.py` zero diff; no motif branches, no v23 code, no new constants beyond the shared `C0=1.0, gamma=0.35, Z=2.5, EPS=1e-12`.
- Tests: m3 50, ffl 45, wedge 45, m4 47, recip 44 passed (logs `pytest_*.log`).
- DDP gloo `world_size=4` rc=0 and CUDA smoke `CUDA_SMOKE_OK` for all five (`ddp_*.log`, `cuda_*.log`).
- Targets/identities under `results/research/issue1036/`; trainers wired to `*_u1b_target.npz` with identity SHA checks and gradient accumulation to global 4096.
- No Stage2/SID/Stage3/Stage4 or training was run. #1035 remains OPEN as the failure/blocking record per this issue.
- Commit `ebb92dd555`.
