## #761 — v7 balanced kernel implementation complete, no training

Diagnosis: graphm3 baseline L3 collision is already `0.0744–0.0752`, so v5/v6's `0.074–0.079` is not the anomaly. The failure is the 9× asymmetric decay on a sparse 146,894-edge graph: v6 far edges reach `0.4847`, while #579 never decays (`min 1.0001`).

v7 removes the wedge lookup and softplus asymmetry. Balanced continuous map `z/(1+|z|)` with `q50` centring: kernel `0.855169–1.123861`, mean `0.990809`, enhanced `47.6058%`, damped `52.3942%`. Same branch shares as v6, but the tail is no longer cut to half.

- `model/*.py` zero diff; stable SVD retained; issue572 calibration unchanged.
- Target `7a56959f…`; 7,852 valid; zero curvature bit-identical to `graphm3.build_arrays`.
- 50 tests passed; 4-rank DDP smoke `DDP_OK world=4 loss=1.63443124 coord=0.01195318`.

No Stage2/SID/Stage3/Stage4 was run. Ready for re-audit.
