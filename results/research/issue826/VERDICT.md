# Issue #826 verdict

**PARTIAL / NEGATIVE on the five-motif conjunction; the ffl target is achieved exactly.**
The v20 mechanism is implemented, tested and hash-bound. At the sharp frontier gate the
graphffl target is **bitwise the #774 v9 target** (Procrustes 0, `K_min 0.8203`), but the
same transition switches m4 and its Procrustes leaves the band (`0.1831`).

## C1–C3

| item | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | diagnosis v20 vs v18/v19/#774 + four references; kernel distributions, Pearson/Spearman, Procrustes; Pareto/impossibility if no constant-free function exists | wedge `0.0435`, m3 `0.0081`, **m4 `0.1831`**, recip `0.0000`, ffl `0.0000` (target = v9 bitwise, `K_min 0.8203`); sweep `v18/lin/mid/sharp` recorded | `DIAGNOSIS.md`, `DIAGNOSIS.json`, `PROBE.json` | diagnosis PASS; five-motif conjunction **FAIL (m4)** |
| C2 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, model zero diff | 14 identical, `graphcoord.py`+`train_rqvae.py` modified, 5 added; model 4/4 byte-identical | `PROVENANCE.json` | PASS |
| C3 | target + identity + sidecar; full pytest; world_size=4 DDP smoke | target sha `e2db5b28…` (= v9), valid 6,883, 71,310 directed edges, 135,118 asymmetric; `57 passed`; gloo world 4 loss `30.431882567997853` | `BUILD_TARGET.log`, `PYTEST.log`, `DDP_SMOKE.log` | PASS |

## Mechanism

`w = clip((a - 0.265)/0.02, 0, 1)`, `a = std(|c|)/mean(|c|)`; the score composition and
the balanced amplitude interpolate from v18 (`w=0`) to the v9 composition + `tanh`
(`w=1`). Gate values: m3 `0`, wedge `0`, ffl `1`, recip `1`, m4 `1`.

## Gate sweep and impossibility

| gate | wedge | m3 | m4 | ffl vs v9 / K_min |
|---|---:|---:|---:|---|
| v18 | 0.0435 | 0.0081 | 0.0425 | 0.0583 / 0.6873 |
| lin `(a-0.16)/0.13` | 0.7857 | 0.0081 | 0.1831 | 0.0000 / 0.8203 |
| mid `(a-0.25)/0.05` | 0.1428 | 0.0081 | 0.1831 | 0.0145 / 0.7950 |
| **sharp `(a-0.265)/0.02`** | **0.0435** | **0.0081** | **0.1831** | **0.0000 / 0.8203** |

`a(m4)=0.789 > a(ffl)=0.291`, so any monotone non-decreasing gate with `w_ffl ≳ 0.82`
necessarily has `w_m4 ≥ 0.82`; m4 measured at `w=1` is `0.1831`. Keeping wedge inside the
band requires `w_wedge ≲ 0.005`, while wedge `a=0.251` sits between m3 and ffl, so the gate
must jump inside `(0.251, 0.291)`. The only way to satisfy all five is a non-monotone
window around `a≈0.291`, i.e. a fitted motif selector, which the no-branch/no-fitted-
transition constraint forbids. This is the Pareto boundary the issue asked to record when
no constant-free continuous transition satisfies all five; no impossibility beyond the
monotone-family proof is claimed.

## Hard constraints

- zero curvature / zero gain: `K ≡ 1` exact and `build_target` bitwise `GF.build_arrays`;
- `c → 0`, `g → 0+` continuous;
- directed invariants: `K>0` finite, `diag=0`, stored CSR order, asymmetry kept;
- one formula, no motif branch, no lookup, no `K_-·K_+`, no `+1` head.

## Closing checks (§6.4)

1. Production code implemented? **YES** — `geokernel_v20_ffl.py`, trainer wiring, target.
2. Required tests executed? **YES** — 57 passed, DDP smoke, red proof.
3. Required training completed? **YES (none required)** — Part 1 forbids training.
4. Infra boundary respected? **YES** — `FROZEN`; `INTEGRITY_BEFORE == INTEGRITY_AFTER`.
5. Executable unfinished task remaining? **NO** for the authorized design search; the
   m4-vs-ffl conjunction requires an owner/audit decision (accept a fitted window or
   re-scope m4), which is outside this issue.

## Knowledge increment

H15 **PARTIALLY RESOLVED**: the score-composition hypothesis is confirmed — at `w=1` the
ffl target is bitwise v9. The five-motif conjunction is **REFUTED for monotone constant-free
gates** (m4 unavoidable). H16 **UNTESTED** (no Stage3 authorized).
