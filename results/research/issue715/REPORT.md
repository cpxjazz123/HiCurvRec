# Issue #715 report — SignedGeodesicRecipRQ v2

## Candidate and mechanism

`stage2_RQ-VAE/TIGER_2018_graphrecip_signedgeo_v2_rq`, copied from
`stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq` at
`7db15627a9668e677cd4ef71f888eee66b6f0a10`. `FROZEN`; the frozen baseline
directory was not modified.

    c = 0.5 * tanh(theta_c)
    theta0 = atanh(-0.1 / 0.5)
    s = d_c(exp_c(head(quantized)), exp_c(target))^2
    loss = Huber(s; delta=1.0)

`c<0` is hyperbolic, `c>0` spherical, `c=0` the frozen component-Huber control.
The distance is computed with `c` as a tensor (no detach), so `ds/dc` reaches the
curvature parameter. `c=0` returns `graph_coordinate_loss` bit for bit.

## Diagnosis fixed

#710's `c_grad` was nonzero only in the first active batch at `c=0`, then exactly
zero for 499 active epochs because the distance read `float(c.detach())`; the
Stage3 number never tested signed curvature. #715 changes the parameterisation
(non-zero initial `theta`), the loss (`Huber(d_c^2)`) and the autograd path.
Evidence: `DIAGNOSIS.md`, `HYPOTHESES.json`, `activation_summary.json`.

## Tests

- `52 passed` (`logs/tests_all.log`), including 20 dedicated v2 tests:
  bitwise `c=0` value **and head gradients**, Euclidean squared value at zero,
  non-zero `∂d_c^2/∂c` at zero, exp/log inverse, continuity, symmetry,
  triangle inequality, antipodal/large clamp, non-zero `c_grad` at `-0.1`,
  both curvature directions, and manual squared-Huber equality.
- 7/7 source mutations detected (`MUTATIONS.md`, `tests/test_mutation.py`).
- Real 4-rank gloo DDP: `DDP_OK world=4 loss=3.18736696 coord=1.53181255 c=-0.099519`
  (`logs/ddp_smoke_v2.log`).
- Real entry: one epoch + SID export passed; behavior graph `NOT_APPLICABLE`.

## Stage2

Official `stage2_845268a3e2e749958b4f7bb1bc067771`, 1000/1000 epochs, 4 ranks,
seed 42, exit 0.

| item | value |
|---|---:|
| `c` initial → final | **-0.1 → +0.0864860** |
| `c` min / max | -0.0997492 / +0.0864858 |
| zero-crossing epoch | 575 |
| active epochs | 500 (501–1000) |
| `c_grad` zero active epochs | **0 / 500** |
| `c_grad` min / max / median | 1.82e-6 / 0.5841 / 0.06373 |
| positive / negative / zero branch calls | 5,112 / 888 / 0 |
| negative-branch epochs | 74 (501–574) |
| SID SHA-256 | `53c919c925e943f33ed395c6acea1b80f738c876308dfe7feb635da9097cd6ff` |
| L3 collision | 0.0546261 |
| `l1_hard_er` | 7.167609 |
| L3 refinement gain | 1.740307 bits |
| entropy L1/L2/L3 | 6.4831 / 11.4029 / 13.1432 bits |
| codebook occupancy | 196 / 231 / 256 |
| distinct L2 prefixes / trigrams | 4,178 / 9,380 |
| quant error / effective rank | 0.5666 / 3.909 (diagnostic warning only) |

The curvature is demonstrably learnable: every active epoch has non-zero
`c_grad`, the hyperbolic branch is called for 74 epochs, and `c` crosses zero
rather than being pinned near it. This resolves the #710 failure mode.

## Stage3

Generation `Dec-06-2026_11-37-00`, 150/150 epochs, 4 ranks, seed 42, beam 20.

| item | value |
|---|---:|
| hits | **2,115 / 24,772** |
| R@10 | **0.0853786533** |
| R@5 / nDCG@5 / nDCG@10 | 0.0687066 / 0.0583123 / 0.0636793 |
| vs `S(recip)=2,162` | **−47** |
| vs frozen baseline 2,132 | **−17** |
| vs `base_rq` 2,093 | **+22** |
| vs R2 163 (2,550) | **−435** |
| vs R2 123 (2,566) | **−451** |

Paired row swaps: baseline 367 gained / 384 lost; `base_rq` 723 / 701;
R2 163 302 / 737; R2 123 512 / 963. First loss: L1 8,486 / L2 11,667 /
L3 1,639 / full SID 865; conditional L2|L1 0.28362, L3|L2 0.64516,
hit|L3 0.70973.

## Audit and archive

- Stage4 `audit_20261206T005028Z`: **PASS**, `archive_ready=true`, `issues=[]`.
- R2: **`r2:genrec/375/`**, 50 files, six-piece layout (Stage2 source tarball,
  `item_sids.json`, `rqvae_best.pth`, `recall.json`, `decode_trace.npz`,
  `decode_trace_table.csv`), ledger entry 375.

## Verdict

Implementation defect fixed; mechanism genuinely tested; scientific result
**negative**: 2,115 < 2,162. Per issue #715 §7 this is the `c`-learns-but-below-
gate branch: record the negative result and close, without tuning, rerunning,
multiple seeds, or ablations. H1 refuted; H0 supported; H2 resolved; H3
supported. H4 (recip's optimal curvature in this parameterisation is positive)
is a single-run observation, not a new training claim.
