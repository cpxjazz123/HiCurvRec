# Issue #567 verdict — MultiScaleCurvKernelRQ

## Outcome

**Phase-A gate A PASSES.**  The multi-scale curvature-adapted geodesic kernel
completes the full Stage2 -> SID -> Stage3 -> Stage4 -> R2 chain and reaches
`2,500` hits, above the required `2,481` (`#501 2,451 + 30`).

## Stage2 and SID gate

| quantity | value |
|---|---:|
| run | `stage2_9dfb3eb5437248119fdad099b8bf9a09` |
| SID SHA256 | `feedca006b752d59b405d65dd99e65dba28e007e0ac5dd17d35dca16d2477b05` |
| collision | `0.03668615198548675` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| raw unique SIDs | `9,559 / 9,922` |
| L1 hard ER | `19.1026853738` |
| quant_error | `0.1347397026` (warning) |
| effective_rank | `12.0285891378` (warning) |
| gate | **`allow=true`** |

Kernel: `c*=[-0.31871453,0.62221783,0.66094804,0.64508620]`,
`tau=0.66094804`, `sigma_fine=3.91695262`, `sigma_coarse=5.23776961`;
kernel weights `min=0.14570022`, `max=0.97262596`, `mean=0.57415225` over
230,728 motif edges.  Target SHA256:
`b7b07cf38c3490d301c76815fa76e8e6fb92e5e153d0dcf8732db9c06feb617e`.

## Stage3

| quantity | value |
|---|---:|
| hits | **`2,500`** |
| Recall@10 | **`0.10092039399321814`** |
| Recall@5 | `0.08222993702567415` |
| nDCG@10 | `0.07464611699832971` |
| L1 / L2 / L3 / full-SID first failure | `12,474 / 7,773 / 1,258 / 767` |
| conditional L2 given L1 | `0.3679460075` |
| conditional L3 given L2 | `0.7219889503` |

| reference | hits | difference (candidate − reference) |
|---|---:|---:|
| #501 graphwedge | 2,451 | **+49** |
| #565 CurvKernel | 2,470 | **+30** |
| #550 CurvDiff | 2,453 | **+47** |
| base_rq | 2,093 | **+407** |
| R2 163 | 2,550 | −50 |
| R2 123 | 2,566 | −66 |

## Stage4 / R2

- Stage4: `PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/stage4/audits/audit_20261203T130821Z.json`).
- R2: six pieces uploaded to `r2:genrec/254/`; all hashes are in
  `results/research/issue139/r2_ledger.json`.

## Hypotheses

- H32 (external geodesic kernel avoids collapse) **SUPPORTED**.
- H33 (the single-scale #565 target reaches the phase-A line) **REFUTED**.
- H35 (Q50+Q25 multi-scale target reaches the line) **SUPPORTED**.
- H34 (assignment/capacity fallback) **UNTESTED**; not exercised because the
  multi-scale candidate passed.

## Knowledge increment

L3 refinement improves when the fine Q25 kernel is added to the Q50 kernel:
hits rise from `2,470` to `2,500` and `L3` first failures fall from `1,286` to
`1,258`, while Stage2/Stage4/R2 remain clean.  The phase-A gate is unlocked;
before any next mechanism, the next gate must be evaluated against the same
frozen rows without retraining this arm.
