# Issue #744 report — K_geo v2 on graphwedge

## Verdict
**Target not met.** Stage3 hits **2,479 / 24,772** (R@10 **0.1000726627**), only **+1** over K_geo v1 (#741, 2,478) and **−131** below the double-kernel target (#579, 2,610). The issue asked for a significant break above 2,478 and for approaching 2,610; v2 does neither.

## Implementation actually exercised
- Candidate `TIGER_2018_graphwedge_geokernel_v2_rq`, copied from `graphcoord/TIGER_2018_graphwedge_rq`; `model/*.py` byte-identical.
- Per-block median normalisation: `r_k = d_k / Q50(d_k)`.
- `S_global = 1 − mean_k r_k²`, `S_local = Σ_k w_k(1−r_k²)`, `w_k=|c_k|/Σ|c|`, `z=S_global+0.2·S_local`.
- Smooth asymmetric map `f(z)=tanh(z)·(2.5−1.5·tanh(4z))`, `K=exp(g·f(z))`; `g=0.40509366`, `c=[−0.3187145,+0.6222178,+0.6609480,+0.6450862]`.
- Target SHA-256 `a1241476…`; 9,913 valid rows.
- Kernel range **0.198281–1.392500**, mean **0.766808**, enhanced **35.97%**, damped **64.03%**. This moved the tail down from v1's 0.667 floor toward #579's 0.161 floor, but the final retrieval moved only +1 hit.

## Stage2
| item | value |
|---|---:|
| SID SHA-256 | `d6953fb8afc31f5244ecb26532698ddabb74a5066fb4cd2567ffb7168871a211` |
| L1 hard ER | 16.4093519406 |
| L3 collision | 0.0399113082 |
| distinct L2 prefixes | 6,487 |
| distinct trigrams | 9,526 |
| refinement gain | 0.837378 bits |
| Stage2 run | `stage2_5650bc53d5bf419c8fd897540e37b5a4` |

## Stage3
4 ranks, private BATCH_SIZE 1024/rank (global 4,096), 150 epochs, seed 42, beam 20, same frozen T5.
Test hits **2,479**, R@10 **0.1000726627**, R@5 **0.0798482157**.

## Why this is not a closed success
The formal Stage3 run was launched directly with `torchrun` (the inherited warm-daemon path had selected single-GPU), so `test_final.json` lacks the MCP `archive_binding` / `archive_binding_sha256` / `stage3_checkpoint_sha256` fields and has no `decode_trace.npz`/`decode_trace_manifest.json`. Stage4 returns **FAIL** for those missing bindings, not for a mechanism defect. A read-only replay of the saved best checkpoint produced 2,514 hits and **1,094 rank mismatches** against the archived predictions, so no trace was written; publishing an unverified trace would violate the decode-trace contract. No R2 upload was made.

## Decision
Do **not** migrate v2 to other motifs and do **not** treat this as the v2 solution. If the graph-supervision line continues, start a clean v3 from the frozen baseline with the same six-item protocol and do not reuse this run as archive evidence.
