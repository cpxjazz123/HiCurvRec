# Issue #823 verdict

**PARTIAL / NEGATIVE on the requested `graphffl` repair.** The v19 mechanism is implemented,
tested and hash-bound, and the four frozen motif targets pass their fidelity thresholds; the
requested significant improvement of `graphffl` vs `#774` v9 is **not** achieved.

## C1–C3

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | diagnosis v19 vs v18/#774 + four references; kernel distributions, Pearson/Spearman, Procrustes | wedge `0.0435`, m3 `0.0116`, m4 `0.0408`, recip `0.0000` (all <0.05); ffl vs v9 `0.053785` (v18 `0.058336`), K_min `0.6977` (v18 `0.6873`, v9 `0.8203`); field Pearson `0.971738`, Spearman `0.997316` | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `PROBE*.json` | PASS as diagnosis; ffl target **FAIL** |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff | head `f750301e…`; 14 identical, `graphcoord.py`+`train_rqvae.py` modified, 5 added; model 4/4 byte-identical | `PROVENANCE.json` | PASS |
| C3 | target + identity + sidecar; full pytest; world_size=4 DDP smoke | target sha `871e05e7…`, digest `07fa9f9c…`, valid 6,883, 71,310 directed edges, 135,160 asymmetric; 62 passed; gloo world 4 loss `30.431882567997853` | `BUILD_TARGET.log`, `PYTEST.log`, `DDP_SMOKE.log` | PASS |

## Mechanism

`v19` keeps the v18 formula except the balanced branch, which blends the v18 map with the
v9 `tanh` amplitude by the parameter-free curvature-anisotropy weight
`beta = clip((std(|c|)/mean(|c|))^2, 0, 1)`:
`f_blend = (1−beta)·f_bal + beta·tanh(z)`, `f_bal = cap·u/(cap+|u|)`,
`cap = WEDGE_GAIN_REF/g`. No motif branch, no lookup, no fitted constant; gate/alpha and
the positive side are unchanged. On FFL `beta = 0.0847`; m3 `0.0237`; m4 `0.624`.

## Design search (why the requested repair is not reachable)

| family | m3 Procrustes | ffl vs v9 | conclusion |
|---|---:|---:|---|
| asymmetric cap (`half/sqrt/pow25/unit`) | 0.348 | 0.058–0.072 | m3 breaks for any material cap change; ffl does not improve |
| tanh blend `β=g` / `β=a` | 0.348 | 0.046–0.049 | ffl improves slightly but m3 breaks |
| tanh blend `β=g²` | 0.0119 | 0.0561 | m3 safe, ffl barely moves |
| anisotropy blend `β=a²` (v19) | 0.0116 | 0.0538 | m3/m4 safe, ffl marginal |
| anisotropy blend `β=a^1.5` | 0.3475 | 0.0505 | m3 cliff |

Root cause of the failure: the v18-vs-v9 gap is dominated by the **score composition**
(`2.0·s_abs + 0.5·s_global + 0.2·s_local` vs v9 `0.5·s_global + 1.0·s_local`), not by
the amplitude cap — even the full v9 `tanh` amplitude on the v18 score gives FFL
Procrustes `0.0672` (worse than v18). In addition, the m3 rank-32 target is knife-edge:
a kernel field with Pearson `0.993` vs v13 already yields Procrustes `0.348`, so any
unified repair strong enough for FFL breaks m3. Reaching both thresholds would need a
regime gate tuned between the m3 and FFL curvature vectors, i.e. a fitted transition,
which the issue forbids.

## Hard constraints

- zero curvature / zero gain: `K ≡ 1` exact and `build_target` bitwise `GF.build_arrays`;
- `c → 0`, `g → 0+` continuous;
- directed invariants: `K>0` finite, `diag=0`, stored CSR order (`out.indptr`/`indices`
  unchanged), asymmetry retained;
- one formula for all five motifs; `beta` is a pure-curvature statistic.

## Closing checks (§6.4)

1. Production code implemented? **YES** — `geokernel_v19_ffl.py`, trainer wiring, real target.
2. Required tests executed? **YES** — 62 passed, DDP smoke, red proof.
3. Required training completed? **YES (none required)** — Part 1 forbids training.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE == INTEGRITY_AFTER`.
5. Executable unfinished task remaining? **NO** for the design-search scope; the remaining
   ffl gap requires a new hypothesis (score composition), which belongs to a future issue.

## Knowledge increment

H13 **REFUTED**: the low-end cap/amplitude repair cannot be strengthened without breaking
m3; v19 only moves `0.0583 → 0.0538` and `K_min 0.6873 → 0.6977`. H14 **UNTESTED**
(no Stage3 authorized). The next hypothesis should target the score composition
(`s_abs`/`s_local` weights), not the amplitude cap.
