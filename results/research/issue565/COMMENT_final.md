## #565 completed — CurvKernelRQ full chain, phase-A gate fails

The external curvature-adapted geodesic kernel is implementation-clean and
prevents the #562/#564 collapse.  It passes the mandatory SID gate and completes
Stage2 -> Stage3 -> Stage4 -> R2:

| item | value |
|---|---:|
| Stage2 gate | `allow=true` |
| SID SHA256 | `3859fdc041ef776b3be5da6697a7dc743b3b0bfa1dbd121ccf61923eabf6bb95` |
| three-level collision | `0.03829873009473894` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| Stage3 hits / Recall@10 | `2,470 / 0.0997093493` |
| Stage3 Recall@5 | `0.0787986436` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/253/` |

**Phase-A gate A is not met:** the line is `#501 2,451 + 30 = 2,481`; the
candidate has `2,470`, short by 11 hits.  Paired differences are `+19` versus
#501, `+17` versus #550, `+377` versus base_rq, `-80` versus R2 163, and `-96`
versus R2 123.

H32 is supported (stability and SID gate), H33 is refuted (recall target), H34
is untested because the failure is a recall shortfall rather than a collapse.
No retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue565/VERDICT.md`,
`results/research/issue565/stage3_analysis.json`,
`results/research/stage4/audits/audit_20261203T123824Z.json`.
