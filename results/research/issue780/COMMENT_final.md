## First segment complete — diagnosis + K_geo v10 implementation, no training

**INFRA_MODE = FROZEN.** The issue forbids Stage2, SID export/admission, Stage3 and Stage4;
none was run. No public Infra path was modified.

**Step 1 — white-box `v9` (2,415) vs `v5` (2,541) diagnosis** (`DIAGNOSIS.md`,
`DIAGNOSIS_V9_VS_V5.json`, 230,728 wedge edges, same stable SVD and #572 calibration):

- kernel field v5 `[0.1606, 0.6719, 1.2270]` (7.29% enhanced) vs v9 `[0.6674, 0.9838, 1.4159]`
  (42.60% enhanced);
- Pearson `0.0016`, Spearman `0.0488`; 79.52% of edges differ by >10%, 40.84% disagree on the
  enhance/damp side;
- 51,840 far Block-0 wedges (`d0 ≥ 8`): v5 mean `K = 0.2522`, v9 `1.0077`; v9's symmetric floor
  `exp(-g) = 0.6669` is reached by **0%** of edges; `q25(D_full) = 3.917`, far mean
  `s_abs = -5.741` — exactly the missing joint term;
- Procrustes of v9 onto v5 target: scale `0.495`, residual `0.869`.

Root cause: v9 removed the joint absolute scale and its `tanh` amplitude is symmetrically locked,
so far joint-geodesic wedges are no longer damped. Competing hypotheses: H-B (SVD/target
construction) refuted — same stable `zero_diag` SVD, same calibration, same motif,
`model/*.py` byte-identical; H-C (noise) not testable (single-seed rule) and bounded by the
measured mechanism divergence.

**Step 2 — `K_geo v10` (no lookup table)** in
`stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq`:

```
r_k = (d_k/σ_k)^2;  D_full = sqrt(Σ d_k^2)
s_abs = 1 − (D_full/q25(D_full))^2;  s_global = 1 − mean r_k
s_block = Σ_k (c_k/Σ|c|)(1 − r_k)
z = 2.0·s_abs + 0.5·s_global + 1.0·s_block
m(z) = P − (P+Q)·sigmoid(−(z−z0)/τ),  z0 = τ·ln(P/Q)
K = exp(g·m(z)),  P=0.5, Q=4.0, τ=3.0
```

`c = [-0.3187145, 0.6222178, 0.6609480, 0.6450862]` and `g = 0.40509366` come only from
`results/research/issue572/` (curvdiff coords sha `287502766…`, stats sha `c4ee4281…`). No knot
`.npz`, no motif branch in the kernel, no binary switch. `m(0)=0`; `K ∈ (0.1979, 1.2245)` at the
frozen gain; strict `K≡1` at `Σ|c|=0` or `g=0`, bit-identical to `GW.build_arrays` end to end
(`raw/coords/mu/sd/valid/item_ids`).

Real target `results/research/issue780/graphwedge_geokernel_v10_coords.npz`:
sha256 `9909529d…`, content digest `4b8c1b35…`, 9,913 valid nodes, kernel
`[0.2058, 1.1284]`, q25/q50/q75 `0.5168/0.8769/0.9911`, mean `0.7533`, enhanced `22.08%` /
damped `77.92%`. Against v5: Pearson `0.9878`, Spearman `0.9925`, Procrustes residual `0.385`
(vs v9 `0.869`) — the far-edge damping floor is released again (`V10_COMPARISON.json`).

**Provenance** (`PROVENANCE.json`, baseline sha `da1abb49321a2b7b4cad47f72bbb07971d58c985`):
copied file-by-file from `graphcoord/TIGER_2018_graphwedge_rq`; `model_diff: []` (byte-identical);
added `geokernel_v10_wedge.py` (`79d5e0cc…`), `curvdiff_mixed.py` (`257b0959…`), `zero_diag.py`
(`7bced25e…`), tests, sidecar; changed `graphcoord.py` (`25442972…`, #751 stable SVD) and
`train_rqvae.py`. `target_identity.json` (`6c3ea309…`) uses canonical `path`/`sha256`/
`content_digest` and the actual signed `c/Σ|c|` weights.

**Tests.** `51 passed in 128.17 s` (`PYTEST.log` sha256 `8f051377…`): zero-curvature bit equality,
`+1e-6→-1e-6` continuity, all-positive/mixed signs, amplitude limits/monotonicity, no lookup
table, far edges below v9's floor, entry self-loop removal + symmetry, same-degree topology
control, `curvdiff` gradcheck with non-zero curvature gradient, zero-weight equivalence,
stable-SVD perturbation, real-target hash binding, `model/*.py` byte identity, plus the copied
graphcoord known-answer/gradient/mutation/reference and trainer-wiring suites.
Real 4-rank smoke: **`DDP_OK world=4 loss=1.63077152 coord=0.00829349`**
(`DDP_SMOKE.log` sha256 `c0dc936b…`, torch 2.8.0+cu128, py 3.9.25, gloo).

**C4 — no training.** No `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq`, no
`_runs/*graphwedge_geokernel_v10*`, no `results/stage3_T5Train/*geokernel_v10*`.

Evidence: `results/research/issue780/{CONTRACT,DIAGNOSIS,RUN_LOG,VERDICT}.md`,
`PROVENANCE.json`, `V10_COMPARISON.json`, `DIAGNOSIS_V9_VS_V5.json`, `PYTEST.log`,
`DDP_SMOKE.log`, `graphwedge_geokernel_v10_identity.json` (`d02e6dea…`), tree
`target_identity.json`. Commit `f94338f89` pushed; local and remote `main` match.

Per the issue's two-segment declaration this closes the first segment (implementation only).
The Stage2/Stage3 run (`v10` vs the `2,541` v5 / `2,451` gate) requires the second-segment
authorization issue; H9 stays `UNTESTED` in `HYPOTHESES.json`.
