# Issue #853 REPORT — RQ-VAE alignment audit + five-motif v23 close-out

## 1. Method

Frozen v23 Stage2 checkpoints (`rqvae_best.pth`, `graphcoord_head.pth`) of all five motifs were loaded
offline. For every valid item the graph Huber loss was recomputed (matching `graphcoord_head.json` to
4e-4). On a deterministic 2,048-item valid sample, separate `autograd.grad` passes measured the
gradient of `recon+quant` and of the graph Huber term w.r.t. encoder / each codebook / decoder / head;
the encoder-gradient cosine and the per-prefix closed-form target R² (L1, L1+L2, L1+L2+L3) were also
computed. No optimizer step, no training, no Stage2/3/4 run.

## 2. Results

| motif | graph Huber | graph:rec encoder | effective (×0.02) | cosine | codebook graph grad | L1 R² / full R² |
|---|---:|---:|---:|---:|---:|---:|
| wedge | 0.2299 | 69.7× | 1.39× | −0.729 | 0 | 0.2565 / 0.2982 |
| m4 | 0.0827 | 62.8× | 1.26× | −0.358 | 0 | 0.1866 / 0.2012 |
| m3 | 0.0425 | 59.1× | 1.18× | −0.897 | 0 | 0.0883 / 0.0968 |
| recip | 0.0558 | 12.7× | 0.25× | −0.960 | 0 | 0.0766 / 0.0971 |
| ffl | 0.2356 | 50.5× | 1.01× | −0.826 | 0 | 0.0813 / 0.1069 |

The head is `Linear(32→32)` on the cumulative quantized vector; no level-specific readout exists.
Post-hoc prefix losses give zero encoder gradient (codebook lookup only, no STE). Per-level STE would
require model changes, so no legal model-free mechanism can add the L1-specific encoder signal.

## 3. Five-motif v23 summary

`SUMMARY_V23.md/json`: arm dir, Git SHA, run_id, SID sha256, target sha256, Stage2 (l1_hard_er,
L1/L2/L3 collisions, occupancy, P/N/C), Stage3 (generation, checkpoint sha256, hits, R@10/5,
NDCG@10/5, first-loss, L2|L1, L3|L2), Stage4 audit id and R2 directory (428/425/431/432/433), plus the
paired block from each issue.

## 4. Verdict

Negative alignment-side conclusion: the alignment term is already large and conflicting, the codebook
path is closed by the frozen STE, and the L1 code is not the target-information bottleneck. No v25
candidate; the five-motif v23 summary closes the series.
