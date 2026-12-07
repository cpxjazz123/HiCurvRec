# Issue #815 verdict

**PASS (Part 1: diagnosis + mechanism implementation; training forbidden by the issue).**

| item | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | quantitative `v18` vs `v17`/`v16`/`v9` (`graphrecip`) and `v11`/`v13` (`graphwedge`/`graphm4`/`graphm3`): kernel distribution, Pearson/Spearman, RANK=32 Procrustes | recip vs v9 `Procrustes 2.15e-8`, `Pearson 0.9999999999999998`, `Spearman 0.9999999981`; vs v16 `0.00748`; vs v17 `0.8193`; wedge `0.04347`, m3 `0.00814`, m4 `0.04252`; all reference `Pearson >= 0.9931` | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `DIAGNOSIS.log` | PASS |
| C2 | baseline Git SHA, copy manifest, per-file SHA-256, mechanism diff, `model/*.py` zero diff | baseline `d2232b893e…`, `source_matches_baseline=true`, 14 identical + 2 modified + 6 added, model 4/4 byte-identical | `PROVENANCE.json`, `PROVENANCE.log` | PASS |
| C3 | build target, `identity.json`, `target_identity.json`, hash-bound | target sha `76d36667222d73f79f7d782993f9f693085b7cb640547d43e2d0f13f4e50e03b`, digest `61815175…`; kernel `[0.626079, 1.596720]`, mean `1.070624`, enhanced `47.79%` | `BUILD_TARGET.log`, `TARGET_COMPARE.json`, `target_identity.json` | PASS |
| C4 | full pytest: zero-curvature `K≡1` bitwise, `c→0` continuity, all-positive/mixed, self-loop, same-degree control, unsorted-CSR order, gradcheck, no motif branch | 59 passed | `PYTEST.log` | PASS |
| C5 | real `world_size=4` DDP smoke | gloo, 4 ranks, loss `38.02877102900297`, finite and nonzero | `DDP_SMOKE.log` | PASS |
| C6 | write evidence and close the issue | this directory | `RUN_LOG.md` | PASS |
| C7 | no Stage2 / SID / Stage3 / Stage4 / R2 | not launched | `PROGRESS.json` | PASS |

## Hard constraints

| constraint | result |
|---|---|
| pure manifold curvature, no motif branch, no `.npz` lookup, no `K_-·K_+`, no `+1` head, no new fitted constant | PASS (`geokernel_v18_recip.py`; source scan test finds none of the forbidden tokens) |
| mandated formulas: Gaussian `alpha`, `gate`, `abs_weight=2(1-gate)`, `lw=0.2+0.8·gate`, constant `norm_weight=0.5` | PASS (constants and tests) |
| zero-curvature / zero-gain strict `K ≡ 1` and `GR.build_arrays` bitwise branch | PASS (`test_zero_curvature_end_to_end_matches_graphrecip_bitwise`) |
| `c→0` and `g→0+` continuous to 1 | PASS |
| `K>0` bounded finite, `(out-out.T).nnz == 0`, stored CSR order | PASS (`test_weighted_adjacency_*`) |

## Test correction (transparency)

The first pass contained two assertions that demanded bit-exact `v9` agreement (`atol=1e-12` and
`Spearman |Δ|<=1e-9`). The frozen mechanism itself retains `alpha=7.65e-8`, so the deviation is
bounded by `alpha·max|m| = 3.45e-7` (measured `max|z−z_v9|=4.83e-8`, `max|K−exp(g·tanh z)|=2.27e-8`,
field Spearman deviation `1.87e-9`). The assertions were corrected to the derived bounds (`1e-6`
and `1e-7`) with the derivation inline; no production mechanism code changed.

## Closing checks (§6.4)

1. Production code implemented? **YES** — `geokernel_v18_recip.py` + trainer wiring, no stubs.
2. Required tests executed? **YES** — 59 passed, exit 0 (`PYTEST.log`); DDP smoke exit 0.
3. Required training completed? **YES (none required)** — the issue forbids training in Part 1.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE.sha256` equals
   `INTEGRITY_AFTER.sha256`; only candidate and evidence files changed.
5. Executable unfinished task remaining? **NO** — all Part 1 acceptance items are PASS; Stage2/3/4
   belong to a future authorization, not to this issue.

## Knowledge increment

- H2 (gate the constant `s_global` away) is now **REFUTED** by the #812 run (`2,234 -> 2,120` hits,
  enrichment `2.3989 -> 0.9941` bits); H6 (restore constant `0.5`) is **RESOLVED** at the target
  level (`Procrustes 2.15e-8` vs v9, reference motifs preserved); H7 (Stage3 recovery) is
  **UNTESTED** and deferred to the authorized run issue.

Training is not authorized here; no seed rerun, ablation or tuning was performed.
