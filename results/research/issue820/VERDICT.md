# Issue #820 verdict

**PASS (Part 1: mechanism implementation + target; training forbidden by the issue).**

| item | issue requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, frozen input SHA; `model/*.py` zero diff | baseline `cc2d1a5a…`; 14 identical, `graphcoord.py` + `train_rqvae.py` modified, 5 added; model 4/4 byte-identical; train/items/metadata/forward match contracts | `PROVENANCE.json`, `PROVENANCE.log` | PASS |
| C2 | zero curvature `K≡1` (<1e-12) + bitwise `GF.build_arrays`; `c→0`/`g→0+` continuity; all-positive/mixed sign; no motif branch/`K_-·K_+`/`+1`/lookup; directed `K>0`, `setdiag(0)`, stored CSR order, asymmetry | all covered; exact `K≡1`, bitwise target equality, continuity bounds, gate 0/1 limits, mixed-sign kernel finite, no forbidden token in source; `out.indptr`/`indices` equal to `w`, `out.data = w.data·K`, `asym = (out−outᵀ).nnz > 0` | `PYTEST.log` (61 passed) | PASS |
| C3 | build target + identity + `target_identity.json`; K distribution + five-motif consistency; full pytest; real 4-rank DDP smoke; write `results/research/issue820/` | target sha `218fe7c1…`, digest `a5aab89c…`, valid 6,883, 71,310 directed edges, 135,128 reweighted asymmetric entries; `K ∈ [0.687285, 1.178928]`, mean 0.986989, enhanced 50%; five-motif regimes in `DIAGNOSIS.md`; 61 passed; gloo world 4 loss 30.4319 | `BUILD_TARGET.log`, `DIAGNOSIS.json`, `PYTEST.log`, `DDP_SMOKE.log` | PASS |

## Kernel decision (FFL regime)

`negative_mass = 0` → `rho = 0` → `alpha = 0`, `gate = 0` →
`K = exp(g·f_bal(z − q50))` with `z = 2.0·s_abs + 0.5·s_global + 0.2·s_local_signed`
and `cap = 0.40509366091111926 / 0.19803038547465807 = 2.0456`. This is the same
zero-hand-tuned v18 function used by #815/#818; the directed FFL calibration lands on the
v13 balanced branch exactly as `graphm3`/`graphm4`, while the reciprocal calibration still
lands on the v9 `tanh` branch (`DIAGNOSIS.md` five-motif table).

## `v18` vs `#773/#774` v9 on the same directed edges

| comparison | value |
|---|---:|
| v9 reference kernel stats drift | 0.0 (exact) |
| field Pearson | 0.9649520058 |
| field Spearman | 0.9973155848 |
| max field abs difference | 0.1330604045 |
| RANK=32 Procrustes v18 vs v9 | 0.0583360253 |
| RANK=32 Procrustes v18 vs Euclidean #498 | 0.9974607185 |
| kernel min / q50 / max | 0.687285 / 1.000000 / 1.178928 |
| enhanced / damped | 50.00% / 50.00% (v9: 41.06% / 58.94%) |

The cap-scaled balanced map re-centres the kernel on 1 and widens the damped tail while
preserving the edge ordering (Spearman 0.9973); the target stays close to, but distinct
from, the v9 target.

## Test correction (transparency)

The documented all-positive score sum was first asserted at `atol = 1e-12`; production guards
(`1e-12` joint scale/distance, `1e-30` block-weight sum) make the algebraic identity exact only
to `3.04e-12` (measured). The assertion was corrected to `atol = 1e-10` with the derivation
inline; no production mechanism code changed.

## Closing checks (§6.4)

1. Production code implemented? **YES** — `geokernel_v18_ffl.py`, trainer wiring, real target.
2. Required tests executed? **YES** — 61 passed, exit 0; DDP smoke exit 0; red proof exit 0.
3. Required training completed? **YES (none required)** — the issue forbids training in Part 1.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE.sha256 == INTEGRITY_AFTER.sha256`.
5. Executable unfinished task remaining? **NO** — C1–C3 all PASS; Stage2/3/4 belong to a future
   authorization.

## Knowledge increment

H10 **RESOLVED** (the unified v18 formula covers the directed all-positive FFL regime with no
branch and builds a valid asymmetric target). H11 **UNTESTED** (a future Stage3 should stay near
#774's 2,437 hits given Spearman 0.9973 and Procrustes 0.0583 vs v9). H9 remains **UNTESTED**.
