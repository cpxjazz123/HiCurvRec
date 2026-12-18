# MotifGraphSID v69 Diagnostic Report - Assignment, Encoder and Readout Geometry Including v68

## Scope and leakage boundary

- Diagnostic-only round; no formal Stage2/Stage3 training.
- Inputs: saved v41/v54/v60/v64/v66/v68 RQ-VAE checkpoints and `motifgraphsid_head.pth`,
  exported Stage2 SID JSONs, Stage2 `training_metrics.jsonl` trajectories, Stage3 result
  JSONs, frozen target (`sha256 4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`),
  and independent `results/stage0_build_parquet_2018/valid.parquet` reference hierarchy
  (stored in `reference_hierarchy`).
- `test.parquet` is never read; training-fusion events are not used for reference.
- Output: `V69_DIAGNOSTIC_ASSIGNMENT_READOUT_GEOMETRY.json`
  (`sha256 3dee4023c4a081673492f8e0d3c89f544d80aff2db9ffe056b79b3875be1e837`).

## 1. Readout geometry (valid rows, frozen target)

| metric | v41 | v54 | v60 | v64 | v66 | v68 |
|---|---:|---:|---:|---:|---:|---:|
| full Huber mean | **.0085** | .0099 | .0100 | .0100 | .0104 | .0104 |
| cos(full p, t) | **.6639** | .5943 | .5894 | .5917 | .5840 | .6019 |
| cos(p1, t) | **.5766** | .4889 | .4828 | .4818 | .4115 | .4787 |
| cos(p_res, t_res) | .3863 | .4436 | .4507 | .4552 | **.5342** | .5140 |
| residual unit Lorentz distance | 1.2093 | 1.1490 | 1.1427 | 1.1361 | **1.0528** | 1.0731 |
| prediction norm mean | **.6192** | .4963 | .4908 | .4905 | .4192 | .3950 |
| p1 norm mean | **.5557** | .4682 | .4624 | .4620 | .3587 | .3189 |
| p_res norm mean | **.2575** | .1469 | .1495 | .1500 | .1789 | .1625 |
| target residual norm mean | .7776 | .8349 | .8407 | .8426 | .8865 | .8781 |
| target residual projection on unit p1 | .0209 | .0207 | .0205 | .0198 | .0528 | **.1598** |
| head weight effective rank | **16.51** | 21.04 | 20.53 | 20.74 | 20.22 | 22.31 |
| head weight condition | 80.1 | 154.9 | 97.4 | 124.7 | 335.2 | 6.28 |
| head bias norm | .1513 | .1894 | .1845 | .1890 | .2116 | **.0889** |
| Stage3 R@10 | **.106168** | .105482 | .103827 | .100436 | .100880 | .101041 |
| Stage3 L3\|L2 / full hits | **.7699 / 2630** | .5739 / 2613 | .5622 / 2572 | .5445 / 2488 | .3462 / 2499 | .4353 / 2503 |

Key findings:

1. **v41 pure Huber readout has the strongest full-readout and level-1 alignment**:
   highest `cos(full p,t)` `.6639`, `cos(p1,t)` `.5766`, lowest Huber `.0085`, largest
   prediction/p1/residual norms, and best Stage3 R@10/L3|L2/full hits. Its head spectrum
   is the most compact (`head weight effective rank 16.51`), even though its quantizer
   effective rank warning is `13.34`.
2. **Explicit residual hyperbolic losses trade full alignment for residual angular
   alignment**: from v41→v54→v60/v64/v66/v68, `cos(p_res,t_res)` rises `.386→.534`
   and unit Lorentz distance falls `1.209→1.053`, but `cos(full)` falls `.664→.584-.602`
   and `cos(p1)` falls `.577→.412-.489`; Stage3 R@10 and deep hierarchy broadly deteriorate.
   v66/v68 over-align residual directions while shrinking p1/prediction norm and raising
   target residual projection onto p1 (`.021` in v41/v54 → `.053/.160`), breaking the
   clean `p1 + p_res` readout geometry.
3. **v68 active-prototype loss partially restores L1 semantics but not full alignment**:
   - L1 active rows `91` (v54 `55`, v41 `138`), max bucket `1365` (v66 `4794`, v54 `834`),
     entropy `4.345 bits` (v54 `4.893`, v41 `6.627`);
   - used-row cosine `.1818` (v54 `.1674`, v41 `.2945`, v66 `0.0001`) and used/unused
     norm ratio `1.153` (v54 `3.963`, v41 `2.814`, v66 `.919`);
   - but table effective rank `18.01` (v54 `8.22`, v41 `7.13`) and head bias norm `.089`
     (v41 `.151`, v54 `.189`) show over-spread prototype geometry and shrunk bias;
   - Stage3 L2|L1 `.3359` rose from v66 `.4190` but L3|L2 `.4353` once again fell below
     v54 `.5739` and v41 `.7699`; R@10 `.101041` remains below v3/v41/v54/v60.
4. The v68 occupancy trajectory peaks at L1 distinct `112`/max bucket `1384` at epoch 300
   then drifts to `91/1365`; although far better than v66's frozen max bucket ~4800,
   it never approaches v54's `55/834` or v41's `138/342` clean shrinking regime.

## 2. Encoder / codebook / conditional structure (v41/v54/v68)

| metric | v41 | v54 | v68 |
|---|---:|---:|---:|
| encoder norm mean | .293 | .466 | .336 |
| encoder centered effrank | 13.34 | 7.14 | 10.10 |
| encoder−quantized L2 mean | .0956 | **.0943** | .0996 |
| L1 table effrank | 7.13 | 8.22 | 18.01 |
| L1 used/unused norm ratio | 2.814 | 3.963 | 1.153 |
| L1 used-row mean cos | .2945 | .1674 | .1818 |
| H(L2\|L1) / H(L3\|L2) bits | 5.707 / **.856** | 6.151 / 2.074 | 5.695 / 2.976 |
| L1 groups / mean children | 138 / 47.59 | 55 / 64.29 | 91 / 26.52 |
| L2 singleton-L3 fraction | **.737** | .514 | .506 |

- v41's deep survival (`L3|L2 .7699`, full `2630`) aligns with its low conditional
  entropy `H(L3|L2)=.856` and high L2 singleton fraction `.737`; v54 has more residual
  entropy (`2.074`) but keeps a larger active L2/L3 prefix set (`3536/9263`); v68's
  residual-level partition is between v54 and v66 but its large L1 bucket (`max 1365`)
  leaves `L1 children mean 26.5` and deep conditional hits behind v54/v41.
- Combined: readout-side explicit hyperbolic terms have plateaued below v41; the
  remaining high-leverage axis is the **motif view-fusion target builder**, where v41's
  attention-weighted Euclidean reverse consensus improved on v38's uniform Euclidean
  consensus, while hyperbolic distance ranking is already used for stop-gradient
  prototype CE but not for reverse-consensus consistency.

## 3. Stage4 MCP refresh (v68 vs v3, invoked this round)

- Bundle: `results/research/motifgraphsid/stage4/TIGER_2018_motifgraphsid_v68_hyperbolic_rq/TIGER_2018_motifgraphsid_v3_rq/4e829b73bb92_5ac79efa7647/collect.json`
  (`sha256 f6889ecbd318e67184e25a0883262e4fba017da49f9839429cb69a0fab4ca6c5`).
- validation paired top10: `1485 vs 806`, delta `+2.745pp`, McNemar `p=2.019e-121`,
  95% CI `[2.503, 2.964]pp`, discordant `806/127`.
- SID layers: L1 `91 vs 46` (collision `.990828 vs .995364`, entropy `4.345 vs 5.100`),
  L2 `2413 vs 4276` (collision `.756803 vs .569039`), L3 `8880 vs 9482` (collision
  `.105019 vs .044346`); migration L1 `.004334`, L2 `.000101`, L3 `0`.
- target geometry: effective rank `24.60 vs 25.31`, neighbor overlap@10 `.4694`, valid
  mask agreement `1.0`.
- v68 vs v41/v54 (retained bundles): validation top10 `1485 vs 1485` delta `0`, p `1.0`,
  CI `[0,0]pp`; target overlap@10 `1.0`; SID v68 vs v41 `91/2413/8880` vs `138/6569/9590`;
  vs v54 `91/2413/8880` vs `55/3536/9263`.

## 4. Next step (v70 specification)

Readout-side hyperbolic variants are exhausted below v41 (`R@10 .106168`) and v54
(`R@10 .105482`, clean quantizer). `HYPERBOLIC_MECHANISM_v70.md` specifies moving the
new coupling to the motif view-fusion target builder: keep v41's exact pure-Huber
readout and v41 target objective, and add **attention-weighted hyperbolic reverse-consensus
consistency** comparing each motif view's detached Lorentz prototype logits with the
fused view's live Lorentz prototype logits. This tests the paper's hyperbolic next-item
ranking and nested-subgroup preservation at the target construction stage without
repeating any readout residual/prototype loss or tuning a new weight.
