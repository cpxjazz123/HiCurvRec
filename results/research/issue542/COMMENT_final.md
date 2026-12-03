## Issue #542 closed — GyroComposeRQ: non-commutative product-manifold code composition

Frozen protocol, one formal run, 24,772 test rows.

**Mechanism**: encoder, RQLayer (incl. L3 Sinkhorn), decoder and rigid linear head stay
Euclidean; only `q1+q2+q3` becomes an ordered product-manifold composition
(`exp_c → a1 ⊕ a2 ⊕ a3 → log_c`, Möbius gyro-addition) with an exact energy projection.
`RQLayer.forward` only gains an optional `return_levels` keyword.

**Stage2** `stage2_7e6956ea75c9423f8fb15842b81ab9cf`: collision 0.077303, audit_loss
0.044783, `l1_hard_er` 12.7126. Curvatures `[+0.0542, +0.0463, +0.0668, +0.0136]`,
energy ratio 1.0, denominator 0.940, non-commutative deviation mean 0.0165 / max 0.1065.
Export `differing_items=0`. Gate: collision 0.0769, quant_error 0.0599.

**Stage3** `Dec-03-2026_14-55-14`: R@10 **0.09333118036492814** (2,312 hits), R@5
0.07548845. Paired: graphm3 −156, #538 −71, #539 −3, gyrocurv2 −68, r2_163 −238,
r2_123 −254.

**Decomposition**: L1 11,920, L2 8,581, L3 1,185, 4th-code 774; L2|L1 0.3323,
L3|L2 0.7225. The composition is functional and energy-safe but the learned curvature is
small and moves the composed vector by ~1.6% on average, so the discrete-code effect is
marginal and L2/L3 regress.

**Conclusion**: H1 refuted; H2/H3/H4 supported. Generation 16 closed.

**Stage4** PASS, `archive_ready=true`, `issues=[]` (`audit_20261203T040739Z.json`).
**R2** `r2:genrec/240/` (49 files, ledger 255). Evidence under `results/research/issue542/`.
