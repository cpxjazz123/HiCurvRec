## #567 completed — MultiScaleCurvKernelRQ passes phase-A gate A

The Q50+Q25 curvature-adapted geodesic kernel completes the full chain and
reaches **2,500 hits**, above the phase-A line `2,481`:

| item | value |
|---|---:|
| Stage2 gate | `allow=true` |
| collision | `0.0366861520` |
| L1 / L2 / L3 unique | `252 / 256 / 256` |
| Stage3 hits / Recall@10 | **`2,500` / `0.1009203940`** |
| Stage3 Recall@5 | `0.0822299370` |
| vs #501 | **+49** |
| vs #565 | **+30** |
| vs #550 | **+47** |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/254/` |

L3 first failures fall from #565's `1,286` to `1,258`; L1/L2 remain at `12,474`
and `7,773`. H35 is supported; H33 is refuted for the single-scale arm. No
retry, seed, ablation, or reference retraining was performed.

Evidence: `results/research/issue567/VERDICT.md`,
`results/research/issue567/stage3_analysis.json`,
`results/research/stage4/audits/audit_20261203T130821Z.json`.
