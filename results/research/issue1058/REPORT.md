# Issue #1058 report — v24 pure-manifold edge-weight curvature

## What was implemented

Five active trees were copied file-by-file from the corresponding Phase 1
Euclidean single-card trees:

- `TIGER_2018_graphm3_v24_edgeweight_active_rq`
- `TIGER_2018_graphm4_v24_edgeweight_active_rq`
- `TIGER_2018_graphffl_v24_edgeweight_active_rq`
- `TIGER_2018_graphwedge_v24_edgeweight_active_rq`
- `TIGER_2018_graphrecip_v24_edgeweight_active_rq`

Each has `v24_edgeweight.py` (identical SHA across trees), trainer wiring, and
`RESEARCH_ALWAYS_ON = True`. No file from `graphcoord/`, `_archive/`, or
`curvature_5motif/` was used as a copy source.

## Mechanism

The node scalar is the centred squared radius of the frozen manifold coordinate
chart. Edge multiplier:

```text
K = exp(g * tanh(c_i * c_j))
g = 1 / (1 + std_valid(c))
```

`c=0` or `g=0` returns frozen Phase 1 arrays and digest without running the
builder. Non-zero branch symmetrises, zeroes the diagonal, and validates
positive finite weights before the frozen diffusion/SVD path.

## Evidence

- `TREE_MANIFEST.json`: 5/5 resolver visibility, model 20/20, source/trainer
  hashes, frozen target SHA, ON target identities.
- `TREE_MANIFEST.json.records[*].target_identity`: gain, edge fingerprint,
  kernel activity, target digest.
- `smoke/*_ddp.log`: gloo world=4.
- `smoke/*_cuda.log`: single-card CUDA.
- `DIAGNOSIS.md`, `HYPOTHESES.json`, `RUN_LOG.md`, `VERDICT.md`.

## Not run

Formal Stage2, SID export/admission, Stage3, Stage4, and formal 2x520 graph
regime probes were not run. `model/*.py` and frozen targets were not modified.
