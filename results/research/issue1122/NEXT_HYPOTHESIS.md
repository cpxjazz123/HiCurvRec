# Next non-parameter hypothesis after v50

## Observation

v50 active target uses top-64 nonzero heat modes; zero modes are retained in
`H_t` with weight 1 but are not active target columns. Stage3 full 1,643 and
L1 8,153 are below Phase 1 (2,136 / 11,604).

## Next hypothesis

Use a **component-wise heat kernel** that splits the operator into:

- zero-mode/component-mean block: active and preserved;
- within-component nonzero block: filtered by `exp(-t lambda)`,

and constructs the rank-32 target from both blocks without letting the 235 zero
modes consume the active nonzero budget. This directly tests H3.

## Boundary

New issue required; no tuning of `t`, gain, alpha, step size or top-k; no repeat
of v50 as-is.
