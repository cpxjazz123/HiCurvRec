# Issue #1137 report - standard augmented Forman target

## Outcome

The first stage is implemented and correct, but the mechanism is **not
identifiable** on the fixed reciprocal graph: edge-level
`Spearman(Fhat, d_i+d_j) = -0.966963`, above the pre-registered `0.9`
threshold. Per contract, no Stage2/SID/Stage3 was run.

## Target

- Formula: `F=4-d_i-d_j+3T`; `Fhat=F/mean|F|`; signed component mean;
  `t_C=exp(-1)exp(-clip(mean Fhat,-1,1))`;
  `beta_C=|mean Fhat|/(1+|mean Fhat|)`.
- 235 components; 2,052 valid items; 3,578 edges; rank 32.
- `s=35.5240357742`; `t_C in [0.3380877,1.0]`, mean `0.3529004`, var
  `0.0018449`; `beta in [0,0.5258308]`, mean `0.0511215`.
- `P0` error `2.37e-15`; after standardisation `3.55e-15`.
- 1,576 moved items (`76.80%`).
- Target SHA `11131b3589df...`; digest `1a499b198ba3...`.

## Why the gate fails

`F=4-d_i-d_j+3T` is strongly degree-dominated. The degree term has variance
`2000.85`, the triangle term `346.76`; edge-level correlation with degree sum is
`-0.96696`. After signed component averaging, `beta` and `t_C` mostly encode
component degree.

## Tests

- 8-graph truth table: dyad `2`, triangle `3`, 4-cycle `0`, K4 `4`, star `0`,
  P4 `1/0/1`, K2,3 `-1`, K3,3 `-2`.
- 9 target tests passed; full tree 73 passed.
- `model/*.py` 4/4; codebook 256.

## Boundary

No Stage2/SID/Stage3/Stage4/R2/replay/training/tuning. v55/v56 are now marked
as custom `2-T` curvature, not Forman-Ricci.
