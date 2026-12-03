## #593 completed — implementation fixed, gate A PASS, gate B FAIL

The four audited defects are fixed in two independent v2 trees; calibrated `kernel_sph_max` is
now `1.2671` (wedge) / `1.0941` (m3), m3 `kernel_weight_min` is `0.4581`, and
`num_components_valid` is `1` / `4` with `unscaled_top32_small_comp_dims = 3`.

| item | graphwedge (A) | graphm3 (B) |
|---|---:|---:|
| Stage2 collision | `0.0377948` | `0.0772022` |
| Stage3 hits | **`2,537`** | **`2,345`** |
| Recall@10 | `0.1024140158` | `0.0946633296` |
| gate line | 2,481 (**+56**) | 2,468 (**−123**) |
| vs #591 / #589 / #579 | +33 / +25 / −73 | −12 / −51 / −21 |
| Stage4 | `PASS` | `PASS` |
| R2 | `r2:genrec/289/` | `r2:genrec/291/` |

The coefficient repair explains +33 of the A gap and is confirmed by the calibrated diagnostics,
but it does not recover `#579`. B remains below `#591`; H2 is refuted and the residual deficit is
assignment/decoder-bound. Tests: 49+58 passed (1 skipped), two DDP smokes. No retry, seed,
ablation or reference retraining.

Evidence: `results/research/issue593/VERDICT.md`, `DIAGNOSIS.md`, `HYPOTHESES.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
