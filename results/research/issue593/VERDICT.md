# Issue #593 verdict — CompScaledRicciRQ v2

## Code repair
All four audited defects are fixed in two independent v2 trees. Calibrated diagnostics now match
the design: `kernel_sph_max` = `1.2670806785576993` (wedge) / `1.0940654094777422` (m3); m3
`kernel_weight_min` = `0.45811511250422915`; `num_components_valid` = `1` / `4`; m3
`unscaled_top32_small_comp_dims` = `3`. Tests: wedge 49 passed/1 skipped; m3 58 passed;
both four-rank gloo smokes `DDP_OK`.

## Outcome

| gate | hits | Recall@10 | line | delta | result | Stage4 | R2 |
|---|---:|---:|---:|---:|---|---|---|
| A graphwedge | **2,537** | `0.10241401582431778` | 2,481 | **+56** | **PASS** | PASS | `r2:genrec/289/` |
| B graphm3 | **2,345** | `0.09466332956563862` | 2,468 | **−123** | **FAIL** | PASS | `r2:genrec/291/` |

A improves over `#591` by **+33** and `#589` by **+25**, but remains **−73** vs `#579`.
B is **−12** vs `#591`, **−21** vs `#579`, **−51** vs `#589`.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_b947a358670144d28571b9bcbdee007d` |
| SID SHA256 | `37dea5713ed4fcb8b037a36e63c67644e9dd37b97d11344b778b4ca6970ee4a6` |
| collision | `0.037794799435597715` |
| quant_error / effective_rank | `0.13097429` / `11.72218` |
| first failure L1/L2/L3/full | `12,446 / 7,673 / 1,288 / 828` |
| conditional L2\|L1 / L3\|L2 | `0.37749 / 0.72319` |
| paired vs #591: hits / pp / swaps | `+33 / +0.1332 / 429/396` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_8aed6b4bf17a44259e1fa148b0a26a5d` |
| SID SHA256 | `1c07bdcec24f2d341dd382c317f631e36051bbbcd20a38f687d24c3c416e0a93` |
| collision | `0.07720217698044751` |
| quant_error / effective_rank | `0.05898176` / `4.03552` |
| first failure L1/L2/L3/full | `12,236 / 8,328 / 1,048 / 815` |
| conditional L2\|L1 / L3\|L2 | `0.33567 / 0.75095` |
| paired vs #591: hits / pp / swaps | `−12 / −0.0484 / 394/406` |

## Hypotheses

| id | status | result |
|---|---|---|
| H1 duplicate `0.5` is the material defect | **SUPPORTED (partial)** | Repair adds `+33` on A and moves `kernel_sph_max` to 1.2671/1.0941, but 73 A hits and all B remain missing. |
| H2 component scaling is the cause; the coefficient is cosmetic | **REFUTED** | B is 2,345, below repaired and unrepaired `#591`; changing the target spectrum alone does not recover the score. |
| H3 frozen assignment/decoder is binding | **SUPPORTED** | A still 73 below `#579`; B remains 123 below `#488` with improved L3 first-failure and worse L1. |

## Knowledge increment
The coefficient bug was real and worth +33 on A, but it is not the whole `#591` deficit. B shows
that repairing the target kernel does not move the assignment-bound score; the residual gap is in
the frozen code assignment/decoder, not the diffusion target. No retry, seed, ablation or reference
retraining was performed.

## Closing checks
1. Production code implemented: yes (v2 trees).
2. Tests executed: yes (107 passed, 1 skipped; two DDP smokes).
3. Training completed: yes (two Stage2 runs, two Stage3 runs, Stage4 PASS, R2 archives).
4. Infra boundary: FROZEN; baseline, `#591` history, `tools/`, `assets/`, `model/layers.py` untouched.
5. Executable work remaining: no.

Evidence: `DIAGNOSIS.md`, `HYPOTHESES.json`, `RUN_LOG.md`, `PROVENANCE.json`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `stage4_audit_a.json`, `stage4_audit_b.json`.
