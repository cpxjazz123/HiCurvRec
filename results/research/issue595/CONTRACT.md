# Issue #595 contract — CurvHierCodeRQ

Mode `FROZEN`. New trees `TIGER_2018_graphwedge_curvhiercode_rq` and
`TIGER_2018_graphm3_curvhiercode_rq` reuse the `#579` signed-Ricci target unchanged. The frozen
`VQLayer` assignment, STE and `quant_loss` expressions are preserved; only an optional read-only
`return_code_vectors` path, a shared frozen-head hierarchical loss and curvature weights are added.

## Root cause and causal path
The flat scalar graph loss reaches the encoder through STE but not directly the three codebooks.
`curvhiercode.py` projects cumulative code prefixes `e1`, `e1.detach()+e2`, `(e1+e2).detach()+e3`
through the frozen head into 8/16/32 spectral bands; the detached prefixes make each band's
gradient strictly diagonal to one codebook. Curvature weights are `w1=0.45-0.25r+`,
`w2=0.30+0.15r+`, `w3=0.25+0.10r+`, all multiplied by `kappa`.

## Predictions / gates
- A `graphwedge` ≥ 2,481 and closer to `#579` 2,610; B `graphm3` ≥ 2,468, run only after A passes.
- `c*=0` makes `kappa=0` and the codebook branch exactly zero; `return_code_vectors=False` is
  bit-identical to the frozen forward.
- Failure of B leaves the negative result as evidence; no seeds, ablations or retraining.
