# Issue #569 verdict — graphm3 multi-scale kernel

## Outcome

The unchanged MultiScaleCurvKernelRQ mechanism migrates to `graphm3` with no
implementation defect, but **phase-A gate B fails**:

$$
\text{candidate}=2,361 < 2,468 \quad (107 \text{ hits short}).
$$

Stage2, SID gate, Stage3, Stage4 and R2 all completed; this is a valid negative
cross-motif result, not an engineering failure.

## Stage2 and SID gate

| quantity | value |
|---|---:|
| run | `stage2_30142ec1ac5f49b184335648d47e82f5` |
| SID SHA256 | `b828fda158048975865826b04e01d2b315673dc0cdcd83dbe9555acea61bf563` |
| collision | `0.07669824632130617` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| L1 hard ER | `12.4476957622` |
| quant_error | `0.0556992921` |
| effective_rank | `2.8036282791` |
| gate | **`allow=true`** |

Calibration on graphm3: `c*=[0.59174591,0.54325897,0.51090944,0.38133621]`,
`tau=0.59174591`, `sigma_fine=0.65813231`, `sigma_coarse=0.80554198`;
kernel weights `min=0.01107023`, `max=0.99277690`, `mean=0.67042051` over
146,894 motif edges; 7,852 valid nodes.  Target SHA256:
`b1e2e476547b608b714cccdded254b8c0dd65f05826502656ffc06090b28084d`.

## Stage3

| quantity | value |
|---|---:|
| hits | `2,361` |
| Recall@10 | `0.09530922008719522` |
| Recall@5 | `0.07625544970127564` |
| nDCG@10 | `0.06992821160552017` |
| L1 / L2 / L3 / full-SID first failure | `12,343 / 8,301 / 1,005 / 762` |
| conditional L2 given L1 | `0.3321264784` |
| conditional L3 given L2 | `0.7565406977` |
| er | `12.4476957622` |

| reference | hits | difference (candidate − reference) |
|---|---:|---:|
| #488 graphm3 | 2,468 | **−107** |
| #551 curvdiff_m3 | 2,289 | **+72** |
| base_rq | 2,093 | +268 |
| R2 163 | 2,550 | −189 |
| R2 123 | 2,566 | −205 |

## Stage4 / R2

- Stage4: `PASS`, `archive_ready=true`, `issues=[]`
  (`results/research/stage4/audits/audit_20261203T133708Z.json`).
- R2: six pieces uploaded to `r2:genrec/256/`.

## Hypotheses

- H36 (unchanged multi-scale kernel transfers to graphm3 with no regression)
  **REFUTED**: −107 hits versus #488.
- The result is stable and gate-clean, so the failure is a target-transfer
  quality issue, not a collapse or implementation error.
- No retry, seed, ablation, permutation, or reference retraining was performed.

## Knowledge increment

The graphwedge finding does not transfer automatically to graphm3: the same
Q50+Q25 kernel that improved graphwedge loses 107 graphm3 hits.  The next
mechanism must address graphm3's different curvature/motif geometry rather than
assume generic multi-scale kernel transfer.
