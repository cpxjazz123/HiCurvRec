# Issue #865 REPORT — complexity and zero-inference-overhead audit

## 1. Method

For each motif: wall-clock the kernel construction (block distances, weights, weighted adjacency),
the target diffusion/SVD/standardisation, and the zero-curvature path (each tree's own
`build_arrays`); peak RSS from `ru_maxrss`. Instantiate the RQ-VAE on CPU from the five arms and the
graphcoord baseline (parameter inventory + forward). Extract the Stage3 T5 parameter lines from each
arm's canonical `HG_Rec.log`.

## 2. Results

Benchmark totals 8.04–61.45 s, zero-curvature 2.64–52.48 s, relative increments −0.026..+2.049;
peak RSS 5.3–7.0 GB. Model inventories are identical (RQ-VAE 1,149,472 / 19 groups; Stage3
non-embedding 5,377,664), with only the data-determined SID vocabulary shifting the T5 embedding
(778–807). The kernel adds no parameters or inference FLOPs; the 1,056-parameter readout is
Stage2-only.

## 3. Verdict

The overhead is confined to the one-off offline target build (seconds to ~1 minute, single CPU);
Stage3 inference is byte-for-byte parameter-free w.r.t. the frozen baseline.
