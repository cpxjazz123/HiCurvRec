# Issue #572 verdict — fixed RicciSignedKernelRQ

## Outcome

Both audited defects are fixed and verified.  **Gate A passes**, but the fixed
zero-hand graphm3 transfer still **fails gate B**:

| gate | hits | line | result |
|---|---:|---:|---|
| A graphwedge | **2,573** | 2,481 | PASS |
| B graphm3 | **2,287** | 2,468 | FAIL (−181) |

## Defect verification

- `D_+(u,v) = sqrt(sum_k d_k^2)` is now used in both target construction and
  identity diagnostics.
- graphm3 `positive_sigma_fine = sigma_fine = 0.658132313433`.
- `K_sph` exponent no longer contains `beta_plus`; graphm3 range is
  `[1.0000631361, 1.0940654095]`, restoring the designed dynamic range.
- wedge `K_sph ∈ [1.0348063496, 1.2670806786]`; `K_hyp` is unchanged.

## Gate A — graphwedge v2

| quantity | value |
|---|---:|
| Stage2 run | `stage2_354a4718b3b048cb9541a3867359d730` |
| SID SHA256 | `54910a348e923235dc7afd5bf38445ba4ee79f815462329ff86a6f77057b4fee` |
| collision | `0.0324531344` |
| Stage3 hits / Recall@10 | **`2,573` / `0.1038672695`** |
| Recall@5 | `0.0836428225` |
| vs #501 / #570 / #567 / #565 | `+122 / +10 / +73 / +103` |
| vs base_rq / R2 163 / R2 123 | `+480 / +23 / +7` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/261/` |

## Gate B — graphm3 v2

| quantity | value |
|---|---:|
| Stage2 run | `stage2_bad2d03e82ea41cb9b2e2f8753ae2ad0` |
| SID SHA256 | `79d3a41de08ede823183f99b54147b614b2820c36be821eadec96332cacfdf76` |
| collision | `0.0714573675` |
| Stage3 hits / Recall@10 | **`2,287` / `0.0923219764`** |
| Recall@5 | `0.0737526239` |
| vs #488 / #551 / multi-scale m3 | `−181 / −2 / −74` |
| vs base_rq / R2 163 / R2 123 | `+194 / −263 / −279` |
| Stage4 | `PASS`, `archive_ready=true` |
| R2 | `r2:genrec/262/` |

## Conclusion

The two fixes are real and improve both gates relative to #570: graphwedge
rises from `2,563` to `2,573`; graphm3 rises from `2,173` to `2,287`.  The
graphm3 result remains below the Euclidean #488 line, so the signed Ricci route
is not yet a cross-motif pass.  No retry, seed, ablation, or reference retraining
was performed.
