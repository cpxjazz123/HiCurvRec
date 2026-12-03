# Issue #591 verdict — CompScaledRicciRQ

## Outcome

**Gate A (`graphwedge`): PASS** at **2,504** hits.  **Gate B (`graphm3`): FAIL** at **2,357** hits.

| gate | hits | Recall@10 | line | delta | result |
|---|---:|---:|---:|---:|---|
| A graphwedge | **2,504** | `0.1010818666236073` | 2,481 | **+23** | **PASS** |
| B graphm3 | **2,357** | `0.09514774745680607` | 2,468 | **−111** | **FAIL** |

A is **−8** vs `#589` (`2,512`) and **−106** vs `#579` (`2,610`); B is **−39** vs `#589`
(`2,396`), **−9** vs `#579` (`2,366`), and **−111** vs the `#488` line (`2,468`).

## Root cause test

The component-volume scaling did what it was designed to do to the target spectrum: `graphm3`
giant-component share `0.7905`, 2,074 components, `spectral_valid_nodes 7,843`; the scaled
top-10 is `[1.4850, 1.2838, …, 1.0765]` (no fragment Perron spike), and `β_comp = 1.1835`,
`τ_comp = 0.4580`.  The score nevertheless fell.  The L2 conditional survival is `0.3415`,
and the L2 first-failure count rose to `8,475` (from `8,108` at `#589`).  **H1 is REFUTED**:
small-component Perron hijacking was not the binding defect of the graphm3 branch.  The
binding defect is the frozen code assignment/decoder; a cleaner target spectrum alone does
not move L2.

`graphwedge` has a single giant component (`99.91%`), so `λ≈1` and the target is essentially
the `#579` target (`scaled_top10` first value `1.47157` vs `1.4715`).  The A result is within
8 hits of `#589` and passes the A line; **H2 is SUPPORTED**.

## Gate A — graphwedge

| quantity | value |
|---|---:|
| Stage2 run | `stage2_1fbb27720a28438cbafe3dee6985f37b` |
| SID SHA256 | `4441f6b5bae2cc0625e7e584878733f5df2280e313e001b0456aa6b6b0c654de` |
| collision | `0.03668615198548675` |
| quant_error / effective_rank | `0.13715640` / `12.0761` |
| Stage3 hits / Recall@10 | **`2,504` / `0.1010818666236073`** |
| Recall@5 | `0.0801711609882125` |
| Stage4 | `PASS` (`audit_20261203T215138Z`) |
| R2 | `r2:genrec/286/` |
| first failure L1/L2/L3/full | `12,450 / 7,669 / 1,366 / 205` |
| conditional L2\|L1 / L3\|L2 / full\|L3 | `0.37762 / 0.70643 / 0.93763` |

## Gate B — graphm3

| quantity | value |
|---|---:|
| Stage2 run | `stage2_0b0e34120cb74b05ba4af6af670557fb` |
| SID SHA256 | `c35dda1462d0566924a962e4d5fa9195dd19130335e304d5962d842befb64eaa` |
| collision | `0.07065107841161056` |
| quant_error / effective_rank | `0.06178584` / `4.27744` |
| Stage3 hits / Recall@10 | **`2,357` / `0.09514774745680607`** |
| Recall@5 | `0.07556919102212176` |
| Stage4 | `PASS` (`audit_20261203T220724Z`) |
| R2 | `r2:genrec/288/` |
| first failure L1/L2/L3/full | `11,902 / 8,475 / 1,182 / 333` |
| conditional L2\|L1 / L3\|L2 / full\|L3 | `0.34149 / 0.73106 / 0.89636` |

## Hypotheses

| id | status | result |
|---|---|---|
| H1 component hijacking is the graphm3 binding defect | **REFUTED** | target spectrum cleaned, B `2,357 < 2,396`; L2 conditional `0.3415`, L2 first failure `8,475`. |
| H2 wedge stays inside the A band | **SUPPORTED** | `2,504`, `+23` over the 2,481 line. |
| H3 removing the dead dual head does not change the score path | **SUPPORTED** | all codebook gradients non-zero in the head-local test; no dual branch in the candidates. |

## Knowledge increment

Component-volume spectral scaling is not sufficient: the m3 target can be made fragment-free
without improving SID quality.  Next work must attack the assignment/decoder coupling (or the
L1→L2 prefix allocation), not the diffusion-target spectrum.  No retry, seed, ablation, or
reference retraining was performed.

Evidence: `results/research/issue591/DIAGNOSIS.md`, `HYPOTHESES.json`, `RUN_LOG.md`,
`stage3_analysis.json`, `stage3_analysis_m3.json`, `PROVENANCE.json`.
