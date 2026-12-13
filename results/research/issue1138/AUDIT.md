# Independent audit receipt - issue #1138

Auditor: `V58Audit3` (read-only; separate from the implementer).

Verdict: **PASS**.

| item | result | key evidence |
|---|---|---|
| E1 clean checkout | PASS | tmp rebuild compares file SHA and digest to tracked identity; no host-only target path in tests |
| M1 rank scope | PASS | explicit `size>=8`; ranks `[12,2,2,3]`; excluded coverage `0.257310`; node-weighted violation `0.0331384 <= 0.05` |
| M2 `t_constant` | PASS | `t_constant` in fail tuple; identity `false`; `t_var=1.43e-3` |
| M3 hard block | PASS | `save_target` raises on FAIL; trainer refuses non-PASS before building `GraphTarget` |
| M4 mutation | PASS | unorthogonalized control has `|rho|>0.9`; normal target has `|rho|=0.0512592` |
| M5 fields | PASS | displacement 235 entries; beta-nonzero 0.772904; excluded rank 0.257310; rank scope min 2 |
| math | PASS | standard F, degree-stratum residual, heat PSD/`H1=1`, `P0Z'=P0Z`, beta=0 bitwise, zero residual gate |
| boundary | PASS | model 4/4; codebook 256/256/256; no Stage2/SID/Stage3/Stage4/R2/training |

Caveats disclosed in `WHITEBOX.md`: rank scope min 2 on 3 components (coverage
3.31%), zero-gate M5 fields fixed and rechecked by the auditor (caveat 2
resolved), host-specific absolute path alongside relative path, and frozen graph
inputs required for rebuild. A later non-blocking audit observation was also
addressed: `beta_nonzero_coverage_items` is now the integer item count (1,586),
with the fraction retained as `beta_nonzero_coverage_fraction`; beta and
`t*lambda2` gates now use the strict per-component maximums stated in the issue.

No auditor edits were made.
