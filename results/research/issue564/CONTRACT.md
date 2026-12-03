# Issue #564 contract — GeoQuantRQ

## Target root cause

`#562` CurvQuantRQ had no implementation defect but collapsed at the SID gate
because its learnable block curvatures received gradients from the absolute
geodesic quantization loss.  Positive curvature strictly shrinks distances, so
the optimizer reduced the loss by moving all four blocks positive; the L1
codebook collapsed to one code.

## Causal path

`#501 graphwedge` coordinates -> encoder -> **frozen #550 curvdiff curvature
`c*` with zero-curvature 100-epoch linear warmup** -> `curvquant` 4x8 block
geodesic code selection and Möbius residual -> hard SID layers -> SID export.

The curvature is a constant tensor, not a parameter.  The zero-curvature epoch
is bit-equivalent to the #501 Euclidean quantizer.  The graph diffusion
coordinate readout is unchanged from `#501 graphwedge`.

## Falsifiable prediction

At the single frozen 1000-epoch Stage2 run, the exported SID has
`collision(three-level) < 0.40`, `allow=true`, and L1 occupancy greater than one.
If not, the mechanism is rejected; Stage3/Stage4 do not run.

## Frozen protocol

- Four-card single-node DDP, 1024 rows/rank, accumulation 1, global 4096,
  seed 42, 1000 epochs, `random_state=42` for KMeans.
- Copy source: `stage2_RQ-VAE/graphcoord/TIGER_2018_graphwedge_rq`; only the
  mechanism files and the minimum wiring may differ.
- `graphcoord.py`, `graphwedge.py`, `graphcoord_reference.py` byte-identical to
  `#501`.
- No `beh` positive/negative pair supervision, no ordinary full-graph
  co-occurrence diffusion, no seed reruns, ablations, or reference retraining.

## Acceptance sequence

1. Tests: zero-curvature equivalence `<1e-6`, warmup `0 -> 0.5c* -> c*`, frozen
   curvature gradient-free, geometry identities, mutation, real four-rank smoke.
2. Stage2 SID and quality record.
3. Existing SID gate; `allow=true` is mandatory.
4. Stage3 T5, four cards, 150 epochs, seed 42, beam 20, same-run decode trace.
5. Stage4 audit `PASS`, `archive_ready=true`, `issues=[]`.
6. Paired report against the frozen reference rows; gate A is
   `Test R@10 >= 2,481`.
