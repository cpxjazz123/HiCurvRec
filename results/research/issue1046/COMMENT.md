Issue #1046 CACI first segment **PASS**; closing for white-box review.

- Mechanism: only the KMeans sample weights for codebook initialisation change, from curvature atypicality `w_i = clip(exp(kappa*gamma*z_i), 0.5, 2.0)` with mean one on valid rows and subset to `train_ids`; target/loss/model/SID untouched.
- The trainer keeps the frozen `init_codebook`, then overwrites each `VQLayer.embed.weight` via the existing `_copy_init_embed` hook; no model file is modified. `c=0`/`gamma=0` returns immediately and leaves the baseline codebooks bitwise.
- Five trees `TIGER_2018_graph<m>_geokernel_u4_caci_rq`; `caci.py` SHA-256 `ddf0f926…` identical; targets remain the Phase 1 files (SHA checked), no new target NPZ.
- Diagnostics: kappa 0.378–0.600, w 0.565–1.747, mean 1, unique 1,776–9,418, enhanced 0.30–0.41; L1 codebook Chamfer 2e-5–3e-5, L2/L3 shift as expected from the L1 cascade.
- Tests 51/46/46/48/45 passed (zero-curvature/gamma bitwise; loud failure if codebook hooks absent); 1-step CPU/CUDA apply CACI once, 3 levels, 10 optimizer steps, finite loss; DDP gloo 4-rank + CUDA smokes PASS; `model/*.py` 20/20 zero diff.
- No Stage2/SID/Stage3/Stage4, no training, no replay. Commit follows.
