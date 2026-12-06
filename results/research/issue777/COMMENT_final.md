## Implementation complete — no training

**INFRA_MODE = FROZEN.** Issue text forbids Stage2/SID/Stage3/Stage4; none was run. No public
Infra path was modified.

**C1 copy / registration.** `stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq` copied
file-by-file from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq` (baseline sha
`963b0ed7a7`). `model/*.py` byte-identical (`model_diff: []`). Added
`geokernel_v9_wedge.py`, `curvdiff_mixed.py`, `zero_diag.py`; changed `graphcoord.py`
(stable-SVD canonicalisation) and `train_rqvae.py` (arm/target wiring). Canonical
`target_identity.json` uses `path` / `sha256` / `content_digest` / `rule_id` and the actual
signed `c/Σ|c|` weights `[-0.1418421, 0.2769146, 0.2941512, 0.2870920]`.

**Frozen inputs.** Curvatures `[-0.3187145, 0.6222178, 0.6609480, 0.6450862]`,
`sigmas [5.0251572, 0.8255763, 0.7992792, 0.8300673]`, `gain = 0.40509366`, all from
`results/research/issue572/{motif_wedge_curvdiff_coords.npz,curvdiff_stats.json}`.
Target: `results/research/issue777/graphwedge_geokernel_v9_coords.npz`,
sha256 `7468a2ea547174cdfffa2ed5a07006f41a11bcd1707c34c1bec631f42387a3a2`,
content digest `d146d154…`, 9,913 valid nodes, kernel `[0.6674494, 1.4158657]`,
mean `0.9838327`, enhanced `42.5973%` / damped `57.4027%`.

**C2 math constraints.**
- Zero curvature (`Σ|c|=0` or `g=0`) returns exact `K≡1`; end-to-end `build_target` is
  bit-identical to `GW.build_arrays` on `raw/coords/mu/sd/valid/item_ids`.
- Curvature/gain come only from the #572 wedge calibration.
- `K>0`, finite, bounded; zero diagonal (explicit self-loop removal + symmetry check);
  crossing-zero `+1e-6 → -1e-6` max jump `< 1e-5`; mixed-sign branches both active.
- Stable SVD: perturbed degenerate subspace principal cosine `> 0.999999`.

**C3 tests.** `47 passed in 76.66s` (`PYTEST.log`). Covers zero-curvature bit equality,
crossing-zero continuity, mixed signs, self-loop removal, same-degree topology control,
`curvdiff` gradcheck with nonzero curvature gradient, zero-weight equivalence, stable SVD
perturbation, real-target hash binding, model byte identity. Tail:
`test_geokernel_v9_wedge.py` 9 tests, `test_stable_svd.py` 2, plus the copied
graphcoord/mutation/reference/trainer suite.
4-rank smoke: **`DDP_OK world=4 loss=1.63077152 coord=0.00829349`** (`DDP_SMOKE.log`).

**C4 no training.** No `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`, no
`_runs/*graphwedge_geokernel_v9*`, no `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v9_rq`.

Evidence: `results/research/issue777/{VERDICT,RUN_LOG,CONTRACT}.md`, `PROVENANCE.json`
(sha256 `eaf5ecad…`), `graphwedge_geokernel_v9_identity.json` (sha256 `03e51c67…`),
`PYTEST.log`, `DDP_SMOKE.log`, tree `target_identity.json` (sha256 `c5a41526…`).
Commit `d9ea39bb5` pushed; local and remote `main` match. Closing directly per the issue's
"完成上述 1–3 项后直接关闭".
