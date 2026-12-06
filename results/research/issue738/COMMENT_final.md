Completed the stage-two common-core analysis (no training).

**Executable template:** `results/research/issue738/unified_template.py`

```
r_k = d_k / sigma_k,  sigma_k = Q0.50(d_k)
E   = sum_k c_k * (1 - r_k^2)
K   = exp(g * alpha * tanh(E)),  alpha = 1.0
A'  = A * K
```

- Mixed curvature with positive and negative `c_k` is handled by the signed per-block energy; all-positive spectra remain ordered local cohesion; `c=0`/`g=0` gives `K≡1`; `K∈[exp(-gα),exp(+gα)]`.
- #734 is the exact per-block case; #729 is the exact two-group reduction (`grouped_v1_kernel`); #730 radial and #732 Q25/Q50 variants are explicitly excluded; #579/#604/#663 double-kernel products remain stage-one evidence, not claimed algebraically identical.
- Five template tests pass (`test_template.py`).

**Stage-three protocol:** one formula for `graphwedge`/`graphm4`/`graphm3`/`graphrecip`, `alpha=1`, four blocks, `sigma_k=Q50(d_k)`, frozen `c`/`g` inputs, rank 32/seed 42/zero-diag/`model/*.py` unchanged; first validation `graphwedge > 2,451`.

**Evidence highlights:** wedge kernel mean `0.6719` (2,611 hits), m4 `1.0333` (2,404), m3 `1.0501` (2,366), recip #729 mixed-sign `1.0640` (2,282); #734 all-positive `1.0495` (2,227) is 55 below #729; #727 one-sided `1.3252` (2,183) is worse. #604 orth head is only +1 over #579 and is excluded from the common core.

Full report: `results/research/issue738/REPORT.md`; comparison data: `COMPARISON.json`. No Stage2/Stage3 was trained or modified.
