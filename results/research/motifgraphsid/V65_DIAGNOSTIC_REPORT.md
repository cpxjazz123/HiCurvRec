# MotifGraphSID v65 Diagnostic Report - Codebook and Encoder Latent Geometry Audit

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: frozen target `motifgraphsid_target_v53_hyperbolic.npz` (sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`), saved v41/v54/v60/v64
  RQ-VAE checkpoints, exported Stage2 SIDs, Stage3 result JSONs, and
  `results/stage0_build_parquet_2018/valid.parquet` (24,772 rows, 156,609 transitions,
  9,913 supported items, 9,885 common valid-supported items).
- `test.parquet` is never read; training-fusion events are not used for the independent reference.
- Output: `V65_DIAGNOSTIC_CODEBOOK_ENCODER_GEOMETRY.json`
  (`sha256=80b78aef41c3838476e460e4e4cfe6e7e799e18172f95844b3ad8ca471a196d2`).

## Codebook and encoder geometry

| metric | v41 | v54 | v60 | v64 |
|---|---:|---:|---:|---:|
| codebook L1/L2/L3 table SVD effrank | 7.13 / 16.64 / 19.84 | 8.22 / 14.27 / 18.20 | 7.35 / 13.94 / 17.98 | 7.86 / 14.27 / 17.88 |
| codebook L1/L2/L3 mean row norm | 0.172 / 0.103 / 0.065 | 0.153 / 0.120 / 0.069 | 0.154 / 0.123 / 0.070 | 0.152 / 0.123 / 0.069 |
| L1/L2/L3 active codes | **138** / 256 / 256 | 55 / 256 / 256 | 49 / 256 / 256 | 52 / 256 / 256 |
| L1/L2/L3 usage entropy bits | **6.63** / 7.72 / 7.95 | 4.89 / 7.73 / 7.97 | 4.68 / 7.70 / 7.96 | 4.82 / 7.72 / 7.97 |
| H(L2\|L1) / H(L3\|L2) bits | 5.707 / **0.856** | 6.151 / 2.074 | 6.153 / 2.265 | 6.110 / 2.174 |
| L1 groups / mean children / max children | 138 / 47.59 / — | 55 / 64.29 / — | 49 / 65.41 / — | 52 / 66.06 / — |
| L2 singleton-L3-child fraction | **0.737** | 0.514 | 0.509 | 0.521 |
| encoder output centered SVD effrank | **13.34** | 7.14 | 5.80 | 6.59 |
| encoder output norm mean | **0.293** | 0.466 | 0.505 | 0.484 |
| quantizer `quant_error` / `effective_rank` | 0.095603 / 13.336 (warning) | .094341 / 7.139 (clean) | .095465 / 5.799 (clean) | .094659 / 6.585 (clean) |

Reference hierarchy enrichment@10 and lifts (independent valid.parquet):

| arm | L1 enrich / lift1->2 | L2 enrich | L3 enrich / lift2->3 |
|---|---:|---:|---:|
| v41 | 7.149 / 2.303 | 16.466 | 18.280 / 1.110 |
| v54 | 4.453 / 3.099 | 13.802 | 26.401 / 1.913 |
| v60 | 4.126 / 3.069 | 12.665 | 16.193 / 1.278 |
| v64 | 4.337 / 3.323 | 14.410 | 17.559 / 1.218 |

Stage3 layer hits / R@10:

| arm | L1 | L2 | L3 | full | L2\|L1 | L3\|L2 | R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v41 | 16048 | 4351 | 3350 | **2630** | 0.2711 | **0.7699** | **0.106168** |
| v54 | 22887 | 5935 | 3406 | 2613 | 0.2593 | 0.5739 | 0.105482 |
| v60 | 23128 | 6087 | 3422 | 2572 | 0.2632 | 0.5622 | 0.103827 |
| v64 | 22911 | 6088 | 3315 | 2488 | 0.2657 | 0.5445 | 0.100436 |

Findings:

1. **v41's advantage is level-1 codebook diversity and deeper L2 uniqueness**: it keeps
   `138` active L1 codes with usage entropy `6.63` bits, more L2 cells with unique L3 children
   (singleton-child fraction `0.737`), and a much lower encoder norm (`0.293` vs `0.47-0.51`) with
   higher encoder output effective rank (`13.34` vs `5.8-7.1`). Its L2/L3 codebook table effranks
   are also highest (`16.64/19.84` vs `13.9-14.3/17.9-18.2`).
2. All residual-readout variants v54/v60/v64 share a clean quantizer (`.0943-.0955` / `5.8-7.1`)
   and the same collapse pattern: L1 active codes fall to `49-55`, L1 usage entropy to
   `4.68-4.89`, encoder norm rises to `0.47-0.51`, encoder effrank drops to `5.8-7.1`, and
   L2 singleton-child fraction drops to `0.51-0.52`; their Stage3 R@10 (`0.1055 -> 0.1004`)
   and L3|L2/full hits trail v41.
3. Readout-loss variants have plateaued: v54 preserves R@10 `0.105482` and clean quantizer,
   v60 keeps the best hyperbolic R@5 `0.084450` and clean quantizer, v64 keeps clean quantizer
   but loses R@10 `.100436`, and live level-1/full/separate-head variants fail. The next axis
   should act on the **level-1 codebook prototype geometry** that distinguishes v41 from all
   residual variants, rather than adding another readout unit-shell term.
4. Hypothesis for v66: add a bounded **level-1 codebook hyperbolic separation loss** that pushes
   the L1 codebook rows apart on the unit tangent sphere (using the monotone relation between
   small Lorentz tangent-chart distance and high cosine, bounded squared positive cosine),
   with fixed total auxiliary budget and v54-style residual readout; test whether active L1
   usage entropy / distinct groups rise back toward `138` and L2 singleton-L3 fraction toward
   `0.737` while preserving clean quantizer and Stage3 R@10.

## Stage4 MCP comparison (v64 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v64_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`.
- validation paired top10: `1485` vs `806`, delta `+2.745pp`, McNemar `p=2.019e-121`, 95% CI
  `[2.503, 2.964]pp`, discordant `806/127`.
- SID: L1 `52` vs `46`, L1 collision `0.994759` vs `0.995364`, L2 `0.653800` vs `0.569039`,
  L3 `0.072868` vs `0.044346`; migration L1 `0.011590`; target overlap@10 `0.4694`,
  effective rank `24.60` vs `25.31`.
