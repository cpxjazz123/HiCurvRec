# Issue #846 VERDICT

**Zero-tuning directed port confirmed.** graphffl gives `alpha = 0.0`, anisotropy `0.291017`
(`w = 1`), gate `0`; the v23 amplitude is `tanh(z)` and the alpha-gated centering is inert.

- Target sha `e2db5b28…` — **bit-identical to v20 #826 and v9 #774** (Procrustes `2.356e-15`),
  valid `6,883`, FFL edges `71,310`; vs v18 #822 `0.058336`.
- kernel `[0.820345, 1.195005]`, mean `0.965694`, enhanced `0.410630`; effrank `4.240253`
  (identical to v20/v9).
- v23 changes only the centering gate: wedge (`alpha=1`) unchanged, m3 exactly v13 (2,414),
  recip numerically v18 (1.9e-8), m4/ffl (`w=1`) inert. This completes the five-motif v23 port.
- `57 passed`; 4-rank gloo DDP PASS; red mutation (forced `alpha=1`) captured; directed adjacency
  zero-diagonal with preserved asymmetry; `model/*.py` byte identical; no training started.
