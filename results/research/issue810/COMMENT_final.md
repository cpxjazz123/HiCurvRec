## Part 1 complete - v17 white-box diagnosis, implementation, target and tests (no training)

**INFRA_MODE = FROZEN.** Locked baseline HEAD `b98f454123`; tree
`stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v17_rq`; no Stage2/SID/Stage3/Stage4 run.

### Root cause of the v16 residual (white box, frozen calibration `rho=5.247812`)

| | v16 | v17 |
|---|---|---|
| `alpha` (wedge envelope leak) | `0.075020` | `7.65e-8` (`rho*exp(-(rho-1)^2)`) |
| `norm_weight` (unsigned dilution) | `0.5` | `7.29e-9` (`0.5*(1-gate)`) |
| reciprocal score | `0.5 s_global + s_local` | `s_local` (pure contrast) |
| kernel min/max, mean, enhanced | `0.5940/1.5692`, `1.0570`, `46.42%` | `0.6264/1.5972`, `1.1069`, `49.44%` |

Selection: the constant-0.5 control is bit-equivalent to v9 (field Pearson `1.0000`, target Procrustes vs v9
`2.15e-8`), so the **gated norm weight** was chosen. v17's target is the closest compared K_geo target to #729:
Procrustes vs v16/v15/v9/#729 = `0.8195 / 0.4858 / 0.8193 / 0.3397`, while the field stays v9-correlated
(Pearson `0.9744`, Spearman `0.9647`; vs v16 `0.9737 / 0.9647`; vs #729 `0.8890 / 0.8820`).

### Fidelity and invariants

- graphwedge/graphm3/graphm4 keep the v11/v13 kernels: field Pearson/Spearman `1.0000/1.0000`, `0.9999/1.0000`,
  `0.9931/0.9987`; Procrustes `0.0435 / 0.0081 / 0.0425` (all `< 0.05`); at gate 0 the Gaussian alpha is exactly
  the old alpha and `norm_weight` is 0.5.
- Zero curvature `K ≡ 1` bitwise; `+1e-6 -> -1e-6` continuity `< 1e-5`; bounded positive; self-loops removed;
  symmetric mirrored; unsigned-CSR entry order preserved; `curvdiff` gradcheck non-zero; no lookup/motif branch.

### Evidence

- Target `results/research/issue810/graphrecip_geokernel_v17_coords.npz`, sha256 `87ebc61b76fffb5551e061a99a26367803ef1448c36caca4aa5022c9f3458af8`, digest `c5def6a1...`, 2,052 valid; sidecar uses `path`/`sha256`/`content_digest`.
- `PROVENANCE.json` (14 identical copy files, `graphcoord.py`/`train_rqvae.py` diffs, 6 added, `model/*.py` 4/4 zero diff, frozen inputs match contracts), `DIAGNOSIS.md`/`.json`, `TARGET_COMPARE.json`, `MODULE_CHECKS.json`, `HYPOTHESES.json`.
- TDD red proof `RED_PROOF.log` (v16 alpha 0.0750 / norm 0.5 fail the v17 specs) -> green `PYTEST.log` **59 passed**; real 4-rank gloo DDP smoke `DDP_SMOKE.log` (finite non-zero gradient).

Stage3 recall remains gated by a subsequent authorised run issue; per the single-seed rule no rerun/ablation/tuning
was performed here.
