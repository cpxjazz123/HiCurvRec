## #758 — binary curvature switch removed

Removed `decay = 1.0 if negative_mass > 0.0 else 0.0`. The decay branch is now continuous and sign-independent:

`f = 0.5·tanh(max(softplus(z)−ln2,0)/0.5) − 4.5·tanh((softplus(−z)−ln2)/4.5)`, `K=exp(g·f)`.

`negative_mass` remains a diagnostic field only; it no longer gates the kernel. The `+1e-6 → −1e-6` curvature perturbation changes `K` by `<1e-5`.

Graphm3 target is now `2a87d27a…`, 7,852 valid, kernel `0.484738–1.197542`, mean `0.965176`, enhanced `47.6058%`, damped `52.3942%` (no 90% collapse, no enhancement-only branch).

- 50 tests passed; zero-curvature target still bit-identical to `graphm3.build_arrays`; `model/*.py` zero diff.
- 4-rank DDP kernel smoke: `DDP_OK world=4 loss=1.63435745 coord=0.01187945`.
- No Stage2/SID/Stage3/Stage4 was run.

Ready for re-audit.
