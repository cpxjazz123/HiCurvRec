# Issue #745 — HypRQ-VAE implementation and alignment

## Identity
- ARM/tree: `stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq/`
- candidate commit: `38e66a6cde4bad34d46376822cf2da73f08f9e73`
- source digest: `45c0d1573c0a50ebf8f379caadce9d7d9c87cb6f0e9d45ac5cd219b11b08d7b8`
- config SHA-256: `b0d712f4991be4f9851e6dfdf9ae432a5e5b2b6914dbcff6652dac3dab7628c6`
- reference: `arXiv:2609.03369v1` + `wulongfeng/HypRQ-VAE@1774564fe89e816e0de56efd9a495b9541a85793`

## Implementation
- `model/hyperbolic.py`: Poincaré `expmap0`, `logmap0`, Möbius addition/subtraction, Poincaré distance, boundary projection.
- `model/hyper_rq.py`: hyperbolic VQ with distance `acosh(1+2||x-e||²/((1-||x||²)(1-||e||²)))` (clamped), Sinkhorn on the last level, author loss pair `(commitment, codebook)`, STE `x_q = x + (x_q-x).detach()`, Möbius residual recursion, hyperbolic K-Means.
- `model/model.py`: tangent `expmap0` -> hyperbolic RQ -> `logmap0` -> decoder; codebook init and `get_indices` use the same hyperbolic path.
- `train_rqvae.py`: `chunk_loss_share` and item-share epoch aggregation retained; `VQ_TYPE="hyprq"` selected in config.

### Minimal framework adaptation
The author's `HypRQVAE.forward` returns `(out, scalar_loss, indices)`; the project trainer consumes per-level `(commitment, codebook)` pairs so its frozen loss registry applies `codebook + beta*commitment` and the mean. This is the same scalar algebra, only the boundary is adapted. No model hyperparameter was changed.

## Author comparison (geoopt PoincareBall c=1, same tensors)
| behavior | max absolute error |
|---|---:|
| `expmap0` | `1.49e-8` |
| `mobius_add` / `mobius_sub` | `0.0` |
| `dist` | `2.24e-7` |
| single-level VQ `x_q` / indices / loss | `0.0` / exact / `0.0` |
| single-level VQ gradient to input | `0.0` |
| two-level `HypResidualVectorQuantizer` aggregate / indices / mean loss | `0.0` / exact / `0.0` |

## Real entry and reload
- `check_entry` real `train_rqvae.py`, 1 epoch: **PASS**, collision `0.032957`, 9,922-item SID exported.
- Checkpoint reload with deterministic CUDA and the same `get_indices`: **differing_items = 0** (`results/research/issue745/reload_check.json`).
- Test suite: **12 passed** (chunk weighting + Poincaré math + VQ/residual/ SK + reload).

## Evidence
- alignment: `results/research/issue354/mechanism_evidence/TIGER_2018_hyprq_rq/alignment/38e66a6cde4b__b0d712f4991b__issue745.json`
- reload: `results/research/issue745/reload_check.json`
- entry log: `results/stage2_RQ-VAE/_conformance/TIGER_2018_hyprq_rq/smoke_run.log`
- tests: `stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq/tests/`

未启动完整 Stage2 或 Stage3，未调参。
