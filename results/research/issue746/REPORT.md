# Issue #746 report — edge attribution and K_geo v3

## Verdict
**Target not met.** Stage3 hits **2,332 / 24,772** (R@10 **0.09413854**), below v1 (2,478), v2 (2,479), and even the frozen baseline (2,451). The v3 kernel is rank-correct relative to #579 (Spearman **0.99983** on 230,728 motif edges) but over-decays the edges that matter for downstream retrieval.

## Edge attribution (#744 vs #579)
| statistic | value |
|---|---:|
| edges | 230,728 |
| Pearson | 0.705636 |
| Spearman | 0.694429 |
| #579 enhances / #744 decays | 34 (0.0147%) |
| #579 decays / #744 enhances | **3,402 (1.4745%)** |
| sign agreement | 69.34% |

The 3,402 disagreeing edges have Block-0 absolute distance median **8.2075**, versus **0.4080** for Blocks 1–3. v2's block-normalised mean loses the absolute Block-0 signal that #579 uses to suppress those edges. This pointed to restoring absolute joint distance, not re-scaling the four blocks.

## K_geo v3 actually exercised
- `u=(D_full/q25(D_full))²`, `S_abs=1−u`; `S_norm=1−mean(r_k²)`; `S_local=Σw_k(1−r_k²)`.
- `z=2·S_abs+0.5·S_norm+0.2·S_local`.
- Rational non-saturating map: `f(z)=z/(1+z/0.5)` for `z≥0`, `z/(1−z/4.5)` for `z<0`; `K=exp(g·f(z))`.
- Bounds `[exp(−4.5g), exp(0.5g)] = [0.1616,1.2247]` at `g=0.40509366`, almost exactly #579's `[0.1606,1.2270]`.
- Target `140c364a…`; 9,913 valid; kernel `0.239461–1.183136`, mean `0.664268`, enhanced 25.34% / damped 74.66%.

## Stage2 / Stage3
| item | value |
|---|---:|
| SID SHA-256 | `aff10970556c87e6868556a4ba3ebcc8f867ec884e49fab742f2c064e6fb350a` |
| L1 hard ER | 18.7140786 |
| L3 collision | 0.0400121 |
| Stage3 hits | **2,332** |
| R@10 | 0.0941385435 |
| R@5 | 0.0748829323 |
| Stage3 launch | MCP `stage3_start`, ddp4, per-rank 4096, global 16384 |
| Stage3 generation | `Dec-06-2026_18-33-28` |

Stage4 returns **FAIL**: `test_final` lacks `stage3_checkpoint_sha256`; `stage3_input_config.batch_size=4096` is rejected by the audit (expects 1024); no `decode_trace_manifest.json`/`decode_trace.npz`. A read-only replay gave **1,044 rank mismatches**, so no trace was written. No R2 upload.

## Decision
Do not migrate v3. The edge-ranking fit to #579 is excellent but the absolute-distance term is too aggressive for end-task retrieval; the next iteration must preserve the #579 ordering **without** collapsing positive utility on the retrieval-relevant tail. This run is not archive evidence.
