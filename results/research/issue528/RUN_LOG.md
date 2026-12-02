# Issue #528 run log

## Mode
`FROZEN`; candidate `stage2_RQ-VAE/TIGER_2018_graphm3_geoalign_rq`, copied file-for-file
from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq` at commit
`be0d1b6405e563c3bcef755db003944821432f14`.

## Root cause and contract
- Diagnosis: every verified curvature variant lost hits where it edited the Euclidean
  RQ-VAE backbone; curvature itself was already verified correct. This round moves the
  geometry to the readout only (`results/research/issue528/DIAGNOSIS.md`).
- Mechanism, causal path, falsifiable prediction and protocol:
  `results/research/issue528/CONTRACT.md`.
- Hypotheses `H1..H4`: `results/research/issue528/HYPOTHESES.json`.

## Implementation
- `geoalign.py`: 4×8 product manifold, `c_k = 0.5 tanh(alpha_k)`, three numeric
  branches (all-negative-exponent hyperbolic identity / 4th-order soft-clamped sphere /
  exact first-order Euclidean window), reference-diameter normalisation on 4,096 frozen
  pairs, dual-scale (full + prefix) block-scaled Huber alignment.
- `model/layers.py` + `model/model.py`: optional `return_parts` exposes the existing
  prefix `q1+q2`; the default numeric path and tokens are bit-identical
  (`test_return_parts_is_bit_identical_to_the_default_path`).
- `train_rqvae.py`: untouched encoder/RQLayer/decoder; geometry head outside the DDP
  model with broadcast init and gradient all-reduce; `alpha` in its own parameter group
  (`lr = 5·LR`, `weight_decay = 0`); dual-scale warm term (ramp 0→0.02, epochs 501–1000);
  audit records full+prefix losses, 4 curvatures, diameter ratios and cross-rank drift.
- `scripts/ddp_smoke.py`: four-rank gloo smoke for the geometry head.

## Tests and mutation coverage
- `python3.9 -m pytest tests -q` -> **54 passed** (13 new geometry/wiring tests).
- Four-rank smoke: `DDP_OK world=4 loss=1.96166527 aux=1.42650282 head_diff=0 curv_diff=0`.
- Mutations and detectors: `results/research/issue528/MUTATIONS.md`.

## Provenance
`results/research/issue528/PROVENANCE.json`: only `model/layers.py`, `model/model.py`,
`train_rqvae.py`, `scripts/ddp_smoke.py` changed vs the baseline; `geoalign.py`,
`geoalign_reference.py`, `tests/test_geoalign.py` added.

## Stage2 formal run (2026-12-03T08:05–08:06)
- dispatch/run `stage2_fa1092b6aebe45e9a43b8447f9974ea5`, four ranks, 1000 epochs,
  exit 0, wall 69.2 s; source digest `b6a80e37...`; smoke PASS.
- SID sha256 `203ee99ba91b1a50937cf90b5379ec8602751a0fb9881020b6d0b1a68fa24be8`;
  occupancy 241/256/256; trainer collision **0.058859** == exported raw tokens;
  layered `l3_collision` 0.058658 (same SID-keyed record).
- endpoint curvature `c = [-0.0110, -0.0073, -0.0036, -0.0039]`, diameter ratio
  `[0.9967, 0.9981, 0.9944, 0.9947]`, `tau = [0.4137,0.2287,0.1582,0.1417]`;
  audit loss full 0.082674 / prefix 0.083170, swap 6.581e-5;
  `head_max_rank_diff = 0.0`, `curv_max_rank_diff = 0.0`.
- the optimizer stays near the Euclidean point: the real alignment errors are small,
  so the curvature is a mild negative (hyperbolic) correction rather than a large bend.
- layered record `results/stage2_RQ-VAE/TIGER_2018_graphm3_geoalign_rq/stage2_metrics/203ee99b....json`.

## Stage3 started
- variant `TIGER_2018_graphm3_geoalign_rq`; SID gate collision **0.05866**, quant_error
  **0.07199** (in band), effective rank **5.590**; `allow=true`, no warnings;
  four ranks, pid 1170770.

## Stage3 same-run trace (2026-12-03T08:10:25 run, 24,772 rows)
- **2,218 hits, test_R@10 = 0.08953657355078314**, R@5 = 0.0712901663168093.
- first failures L1/L2/L3/full = 10,815 / 8,366 / 1,876 / 1,497; survivors
  **13,957 / 5,591 / 3,715**; conditional L2|L1 **0.40059**, L3|L2 0.66446,
  4th-code survival 0.59704; `er = 17.666`.
- **prefix record**: L1 +1,456 / L2 +1,194 / L3 +479 versus graphm3, with the
  encoder/RQLayer/decoder unchanged — the clean-backbone hypothesis is confirmed.
- paired: graphm3 −250 (−1.009 pp), #527 −6 (−0.024 pp), base_rq +125 (+0.529 pp),
  R2 163 −332, R2 123 −348.
- the whole deficit is the 4th code: 1,497 loss vs graphm3 768, exactly the
  H5 bottleneck; Stage4 `verdict=PASS`, `archive_ready=true`, `issues=[]`.

## Stage4 and archive
- `stage4_audit`: `verdict=PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/issue528/stage4_audit.json`, audit 20261202T212045Z).
- R2: `r2:genrec/228/` (50 files, 24 recall keys), log `r2_upload.log`.
