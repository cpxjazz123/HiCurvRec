# Issue #522 closed — the hierarchical Forman-Ricci mechanism is correct and loses 171 hits to `graphm3`

## Final run (single frozen four-rank protocol, 24,772 test rows)
| reference | hits | Δ hits | Δ pp |
|---|---:|---:|---:|
| **`TIGER_2018_graphm3_hiercurv_rq`** | **2,297** | — | — |
| `graphm3` (Euclidean, trigger) | 2,468 | **-171** | -0.690 |
| #517 `graphm3_gyrocurv2` | 2,380 | -83 | -0.335 |
| `base_rq` | 2,093 | +204 | +0.824 |
| R2 163 `graphcoord` | 2,550 | -253 | -1.021 |
| R2 123 `beh_rq` | 2,566 | -269 | -1.086 |

`test_R@10 = 0.09272565800096884`; no phase-2 migration (trigger not met).

## Layer decomposition
| stage | graphm3 | #517 | this arm |
|---|---:|---:|---:|
| L1 survivors | 12,501 | 12,560 | **12,954** |
| L2 survivors | 4,397 | 4,572 | 4,327 |
| L3 survivors | 3,236 | 3,237 | 3,153 |
| final hits | 2,468 | 2,380 | 2,297 |
| L2\|L1 | 0.3517 | 0.3640 | 0.3340 |
| L3\|L2 | 0.7360 | 0.7080 | 0.7287 |

First-failure counts 11,818 / 8,627 / 1,174 / 856; `er = 0.095107 / 0.007064 = 13.464`.
The field buys the best L1 of the family (+453 over graphm3) and returns it at L2/L3;
H1 (L3 decoupling recovers the fine-residual loss) is refuted.

## Mechanism evidence
- Forman-Ricci target: 7,852 valid / 2,070 masked, positive share 0.5,
  range [-0.241, 0.25], sha256 `d82b20e0...73750e`.
- Endpoint all-train prefix curvature mean 0.0265 (std 0.0720, 66.0% positive),
  `c3 = [0.0280, 0.0262, 0.0397, 0.0351]`, Ricci Pearson 0.374 / Spearman 0.339.
- Per-eval snapshots: positive share 0.78 -> 0.44 -> 0.60; `c3` 0.0036 -> 0.0397;
  `ricci_loss` 1.76e-5 -> 1.59e-4; endpoint `audit_loss` 0.044435 (swap 6.37e-5).

## Acceptance checklist
| item | result |
|---|---|
| Forman-Ricci formula + target | exact path/clique/cycle tests, tamper rejection, distribution recorded |
| per-sample `c(B,4)` forward/gradient | gradcheck passes |
| zero-curvature / cold | cold bitwise vs `F.linear`; warm `c=0` equals linear at 1e-6 (not bitwise; see deviation) |
| L3 independence | `∂HierGyroLinear/∂q3 = W` exactly at `c3=0`, `c12=-0.45`, prefix norm 1.5 |
| Ricci gradient isolation / dual drive | encoder `None` under the anchor; `alpha0/W_kappa/alpha3` all finite non-zero under recon+graph; field `wd=0`, `lr x5` |
| mutation A-D | all caught (`test_hiercurv_spec.py`, `test_hiercurv_isolation.py`) |
| rank-0 `_skip_ddp_reduce` | regression test; deadlock found and fixed before the formal run |
| DDP smoke / real run | `DDP_OK world=4`; four-rank 1000-epoch run exit 0, 81.3 s |
| SID gate | collision 0.0752, quant_error 0.060, effective rank 4.24, `allow=true` |
| Stage3 same-run trace | `Dec-03-2026_04-51-35`, 150 epochs, beam 20, all trace artifacts present |
| Stage4 | `verdict=PASS`, `archive_ready=true`, `issues=[]` |
| R2 | `r2:genrec/222/` (55 files, 24 recall keys) |

## Engineering faults fixed before/around the formal run
1. the copied tree carried `ARM_NAME=TIGER_2018_graphm3_rq`; the smoke worker was stopped
   before any artifact was written and the arm renamed;
2. a rank-0-only curvature forward ran after the skip flag was cleared and deadlocked at
   epoch 549; fixed with `_rank0_rq_inference` + regression test; the stopped dispatch is
   not a formal run.

## Decisions and knowledge
- Keep the Forman-Ricci anchor and `HierGyroLinear` as documented but stop this line: the
  phase-2 migration (`graphwedge`/`graphm4`/`graphffl`) is not triggered.
- The last -88 of #517 are not explained by shared curvature squeezing L3: separating
  `c12`/`c3` makes L3 slightly worse. Curvature work must change the supervision or the
  graph topology, not the readout curvature map.
- Hypothesis file: H1 REFUTED, H2 UNTESTED, H3 UNTESTED, H4 SUPPORTED.
- Deviations: curvature snapshots per 50 epochs (not per epoch); field saved as
  `hiercurv_field.pth` with its SHA inside `graphcoord_head.json` instead of being
  embedded in `graphcoord_head.pth`.

Artifacts: `results/research/issue522/` (contract, diagnosis, hypotheses, mutations,
stage2/3/4 records, analysis, R2 log, verdict); Stage2 run
`stage2_2ed6537c297f442b83a801e9d63c4061`; R2 `r2:genrec/222/`.
