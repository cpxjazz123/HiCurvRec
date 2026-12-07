# Issue #843 VERDICT

**Zero-tuning port confirmed.** graphrecip gives `alpha = 7.6490523e-8`, anisotropy `0.515873`
(`w = 1`), gate `0.9999999854` (≈1); the v23 amplitude is the v18 `tanh(z)` branch, and the
alpha-gated centering term is inert at this magnitude.

- Target sha `e662d6d1…`, valid `2,052`, edges `7,156`; kernel `[0.626079, 1.596720]`,
  mean `1.070624`, enhanced `0.477921`; effrank `31.9534855124` vs v18 `31.9534855122`.
- vs v18 #815: Procrustes **1.926e-8** (raw max Δ `2.98e-8`); vs the #729 Stage-1 target `0.825`.
- v23 differs from v22 only by the centering gate: wedge unchanged, m3 = v13 (#840 2,414),
  m4/ffl tanh branches unchanged. graphrecip moves only `1.9e-8`.
- `48 passed`; 4-rank gloo DDP PASS; red mutation (forced `w=0`) captured; `model/*.py` byte
  identical; no training started.
