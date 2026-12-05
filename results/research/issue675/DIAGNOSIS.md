# Issue #675 diagnosis — spherical quantizer

## Phenomenon

m3 remains below S(m3)=2,397 after target-coordinate experts (#673 2,281; v2 2,301; baseline_ref 2,367). The issue moves the intervention from target coordinates to the quantization geometry: K3 is a closed positive-curvature motif, so put the codebook on a positive-curvature sphere and assign with geodesic distance.

## Critical measurement

The issue prescribes `c = clamp(κ̄/(1+κ̄), 0, cmax)` with `κ̄` the mean Ollivier–Ricci curvature of the m3 motif graph. A deterministic 4,096-edge exact ORC sample (uniform neighbour measures, seed 42) gives `κ̄ = −0.4487002`, positive share `0.0097656`. Therefore `c = 0` under the prescribed clamp. This is not a tuning choice; it is the measured sign of the graph's ORC.

## Consequences

- At c=0, `exp/log` are the identity and `RQLayer` selects the frozen `VQLayer`; the mechanism is a no-op relative to the frozen m3 quantizer.
- The spherical implementation is still complete and tested at synthetic c>0, so a future positive-curvature graph or a corrected curvature definition can exercise it.
- The Stage3 result is expected to be baseline-like and cannot reach S(m3)=2,397 through this activation.

## Competing explanations

| ID | Explanation | Prediction |
|---|---|---|
| H1 | Positive m3 ORC activates the spherical codebook and lifts m3 ≥2,397. | c>0 and ≥2,397. |
| H2 | m3 ORC is not positive under the prescribed measure, so c=0 and the expert is a no-op. | c=0, baseline-like Stage3. |
| H3 | Spherical implementation/equivalence is wrong. | c=0 or exp/log tests fail. |
| H4 | Any change is attributable to the quantizer rather than target/protocol drift. | target unchanged, source bound. |

H3 is tested first. H2 is the observed outcome. The issue's c=0 hard equivalence is the gate.

## Six pre-training questions

1. **Problem:** whether m3's gap is in quantization geometry, not target coordinates.
2. **Evidence:** m3 audit loss 0.0452 and all target-coordinate experts failed.
3. **Causal path:** geodesic assignment on a positive-curvature sphere should reduce cross-face code assignments.
4. **Difference:** first change to the quantizer rather than the target.
5. **Metric:** Stage3 `test_R@10`; ≥2,397.
6. **Knowledge if it fails:** whether the m3 graph has the positive curvature the hypothesis requires; here it does not (κ̄<0).

## Boundary

Prescribed c mapping only; no test tuning. c=0 must be bitwise baseline.
