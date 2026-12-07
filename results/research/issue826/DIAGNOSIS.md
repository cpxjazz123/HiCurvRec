# Issue #826 — `K_geo v20`: curvature-anisotropy score transition on `graphffl` (5/5)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v20_rq` (Part 1 only; no training).
Evidence: `PROBE.json`/`PROBE.log` (gate sweep), `DIAGNOSIS.json` (final v20), target
`results/research/issue826/graphffl_geokernel_v20_coords.npz` sha256
`e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd`, valid 6,883.
**Note: the sharp-gate v20 target is bitwise identical to the #774 v9 target**; at
`w = 1` the mechanism is exactly the v9 composition and `tanh`.

## Starting point (#823)

`#823` showed the v18-vs-v9 gap is not the amplitude cap: the full v9 `tanh` on the v18
score gives FFL Procrustes `0.0672` (worse than v18 `0.0583`); the score composition
(`2.0 s_abs + 0.5 s_global + 0.2 s_local` vs `0.5 s_global + 1.0 s_local`) dominates.

## Mechanism

```
a(c) = std(|c|) / mean(|c|)
w    = clip((a - TRANSITION_LOW) / TRANSITION_WIDTH, 0, 1)
z    = 2(1-gate)(1-w) s_abs + 0.5 s_global + [(1-w)(0.2+0.8 gate)+w] s_local
f_blend = (1-w) f_bal(cap) + w tanh(z)
amp_bal = (1-gate) f_blend + gate tanh(z)
K = exp(g_eff [(1-alpha) amp_bal + alpha m_asym])
```

At `w=0` exactly v18; at `w=1` exactly v9 (score + tanh). The final candidate uses the
sharp frontier gate `TRANSITION_LOW = 0.265`, `TRANSITION_WIDTH = 0.02`.

Anisotropies: m3 `0.154`, wedge `0.251`, ffl `0.291`, recip `0.516`, m4 `0.789`.
Gate values: m3 `0`, wedge `0`, ffl `1`, recip `1`, m4 `1`.

## Gate sweep (`PROBE.json`)

| gate | wedge w / Proc | m3 Proc | m4 Proc | ffl w / Proc vs v9 / K_min |
|---|---|---|---|---|
| v18 | 0 / 0.0435 | 0.0081 | 0.0425 | 0 / 0.0583 / 0.6873 |
| lin `(a-0.16)/0.13` | 0.70 / **0.7857** | 0.0081 | **0.1831** | 1 / 0.0000 / 0.8203 |
| mid `(a-0.25)/0.05` | 0.02 / **0.1428** | 0.0081 | **0.1831** | 0.82 / 0.0145 / 0.7950 |
| **sharp `(a-0.265)/0.02`** | **0 / 0.0435** | **0.0081** | **0.1831** | **1 / 0.0000 / 0.8203** |

## Final v20 measurements (`DIAGNOSIS.json`)

| motif | v20 Procrustes vs reference | threshold | verdict |
|---|---:|---:|---|
| graphwedge vs v11 #786 | 0.0435 | <0.05 | PASS |
| graphm3 vs v13 #797 | 0.0081 | <0.05 | PASS |
| graphm4 vs v11 #788 | **0.1831** | <0.05 | **FAIL** |
| graphrecip vs v18 #818 | 0.0000 | <0.05 | PASS |
| graphffl vs v9 #774 | **0.0000** | <0.03 | **PASS** |
| graphffl `K_min` | **0.820345** | >0.78 | **PASS** |

The ffl target is achieved exactly (bitwise v9 target), but m4 leaves the fidelity band.

## Impossibility of the five-motif conjunction under a monotone gate

1. To reach the ffl target, the sweep shows the gate must be `w_ffl ≳ 0.82`
   (`mid` gives `0.0145` and `K_min 0.795`); at `w_ffl = 1` the target equals v9.
2. `a(m4) = 0.789 > a(ffl) = 0.291`. Any **monotone non-decreasing** `w(a)` therefore has
   `w_m4 ≥ w_ffl ≳ 0.82`; the measured m4 Procrustes at `w=1` is `0.1831`, far outside
   `0.05` (the m4 target is a different score/amplitude family: v11 affine envelope with
   `2 s_abs`).
3. To keep wedge inside the band, the sweep shows `w_wedge ≲ 0.005` is required
   (`w=0.02` already gives `0.1428`); wedge `a=0.251` lies between m3 `0.154` and ffl
   `0.291`, so the gate must jump within `(0.251, 0.291)`.
4. Satisfying wedge/m4/ffl simultaneously therefore requires `w ≈ 0` at `a=0.251` and
   `a=0.789` but `w ≈ 1` at `a=0.291` — a non-monotone window around the ffl anisotropy,
   i.e. a fitted motif selector, not a continuous monotone curvature transition. The only
   monotone gate that reaches the ffl target (sharp) leaves m4 at `0.1831`.

This is the Pareto boundary the issue asked to record when no constant-free continuous
transition satisfies all five motifs. The v20 candidate is the **best legal monotone
frontier**: 4/5 fidelity and the full ffl repair; m4 is the single unavoidable casualty.

## Hard constraints (v20 implementation)

- zero curvature / zero gain: `K ≡ 1` exact and `build_target` bitwise `GF.build_arrays`;
- `c → 0`, `g → 0+` continuous;
- directed invariants: `K>0` finite, self-loops removed, stored CSR order, asymmetry kept;
- no motif branch, no `.npz` lookup, no `K_-·K_+`, no `+1` head; the transition uses
  only the curvature anisotropy.

## Conclusion

The score-composition hypothesis is **confirmed for ffl**: at `w=1` the v20 target is
bitwise the #774 v9 target (Procrustes 0, `K_min 0.8203`). But the issue's five-motif
conjunction is **not satisfiable by a monotone constant-free anisotropy gate**: reaching
the ffl regime necessarily switches m4 (`0.1831`). This is recorded as a negative
five-motif result; a future issue must decide whether to accept a fitted window or to
give m4 its own fidelity analysis.
