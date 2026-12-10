Issue #1039 CALK first segment **PASS**; closing for white-box review.

- Mechanism: frozen Phase 1 target/graph/model; only the Stage2 graph-coordinate loss is reweighted by `w_i = clip(exp(kappa*gamma*z_i), 0.5, 2.0)`, with `kappa=||c||/(||c||+1)`, `z` from the curvature-atypicality score `||u_i - median(u)||`. Constants `C0=1.0, gamma=0.5, Z=2.5, W_MIN=0.5, W_MAX=2.0`.
- Bounded+mean-one: the clipped kernel is rescaled by the deterministic `s` solving `mean(clip(s*w,0.5,2))=1`; weights stay in bounds and mean exactly 1 on valid rows.
- `||c||_1=0` or `gamma=0` passes `row_weights=None` and calls the frozen `graph_coordinate_loss` directly — bitwise (tests assert `torch.equal`).
- Five trees `TIGER_2018_graph<m>_geokernel_u2_calk_rq` copied from `graphcoord/<m>_rq`; only ARM name, calibration load and the loss call site changed. Target path/identity and `model/*.py` untouched; no new target NPZ.
- `calk.py` SHA-256 `fe235ab8…` identical in all five; constants identical; no motif names, no v23/U1 tokens.
- Tests: m3 51, ffl 46, wedge 46, m4 48, recip 45 passed. Gradcheck non-zero in c and raw.
- 1-step CPU/CUDA: 10 weighted calls, 10 optimizer steps, graph loss > 0 for all five; DDP gloo 4-rank and CUDA smokes PASS.
- Diagnostics: kappa 0.378–0.600, w 0.566–1.747, mean 1, enhanced share 0.30–0.41; no degenerate motif.
- `model/*.py` 20/20 zero diff. No Stage2/SID/Stage3/Stage4, no formal run, no replay.
- Evidence: `results/research/issue1039/{IMPLEMENTATION.md,calk_diag.json,EVIDENCE.json,model_zero_diff.json}`; commit follows.
