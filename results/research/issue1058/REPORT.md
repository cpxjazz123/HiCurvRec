# Issue #1058 report — v24 recip pilot

## Scope

Pilot-first: only **recip** is implemented. No other motif active tree was
created. The pilot tree is
`stage2_RQ-VAE/TIGER_2018_graphrecip_v24_edgeweight_active_rq`, copied
file-by-file from the Phase 1 Euclidean reciprocal tree.

## Mechanism

The node scalar is the centred squared radius of the frozen manifold coordinate
chart. Edge multiplier:

```text
K = exp(g * tanh(c_i * c_j))
g = 1 / (1 + std_valid(c))
```

`c=0` or `g=0` returns frozen Phase 1 arrays and digest without running the
builder. The non-zero branch symmetrises, zeroes the diagonal, and validates
positive finite weights before the frozen diffusion/SVD path.

## Evidence

- `TREE_MANIFEST.json`: resolver visibility, model 4/4, module/trainer hashes,
  frozen target SHA, ON target identity.
- `TREE_MANIFEST.json.records[0].target_identity`: gain, edge fingerprint,
  kernel activity, target digest.
- `smoke/graphrecip_ddp.log`: gloo world=4.
- `smoke/graphrecip_cuda.log`: single-card CUDA.
- `DIAGNOSIS.md`, `HYPOTHESES.json`, `RUN_LOG.md`, `TEST_LOG.md`, `VERDICT.md`.

## Not run

Formal Stage2, SID export/admission, Stage3, Stage4, and formal 2x520 graph
regime probes were not run. `model/*.py` and frozen targets were not modified.
