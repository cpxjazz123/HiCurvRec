# Issue #376 RUN_LOG

- Issue: https://github.com/cpxjazz123/HiCurvRec/issues/376
- Title: Distill prefix-conditioned item-graph diffusion into RQ-VAE fine codes
- Body sha256: `490d05fb47466ca5855c249e327c211454bd6aa973cb6821f955888c8ad00571`
- Code review base: `2c6a4900ee6b01e83735a901e4e6548598042ca3`
- Mode: `FROZEN` (no public-Infra authorization in the issue; candidate code, its tests and the graph/target evidence only).
- Training required: yes (Stage2 SID then Stage3 `test_R@10`).

## Acceptance checklist

| ID | Requirement | Check |
|---|---|---|
| C1 | Candidate on the frozen RQ-VAE path; reuse the verified undirected adjacent-transition counts from the 2018 frozen training graph; build sparse weighted `P + 0.5 P²`; training split only; no test information; keep self-loop removal, provenance and fingerprint verification. | graph SHA `84282ee1...`, train SHA `813b24b...`, no test read |
| C2 | Remove the original beh positive/negative pair term and #369's L1 diffusion term. Each auxiliary loss computes ancestor prefixes from the current public hard quantization rule, with gradient stopped. L2 uses neighbours sharing L1; L3 shares L1/L2. Filter the full sparse diffusion support by the shared prefix first, then take the 32 largest weights, renormalise, item_id tie-break, remove self and non-positive weights, skip rows with fewer than two supports. Public hard prefix, Sinkhorn cost, SID length and budget unchanged; the auxiliary forward does not update quantizer state. | code + deterministic tests |
| C3 | Each layer forms an in-support co-assignment distribution from the FP32 soft code distribution of its pre-quantization residual: `q = softmax(-d/0.2)` (frozen quantization cost); `p_hat ∝ q_anchor·q_neighbour`, normalised in the filtered support; `KL(p_graph || p_hat)` per layer, mean of valid rows, two valid layers equally weighted, zero when no valid layer. Behaviour weight cap 0.20 and the original ramp; gradients to encoder and the current fine codebook; parent prefixes no gradient and auxiliary term does not update parent codebooks. Fixed single-card effective batch and all frozen settings; KMeans `random_state=42`. | gradient tests |
| C4 | Implementation contract: same-parent mask applied before top-32; isolated/single/empty layers finite; skipped rows no gradient; auxiliary off matches the public quantization/export itemwise; one-hop edge/weight-preserving local rewiring changes the supervision distribution only when the valid two-hop same-parent structure changes; verify independent L2/L3 gradients, no cross-level updates, support coverage and codebook non-degeneracy statistics. | tests |
| C5 | Reload actual checkpoint, verify mechanism, SID hash, per-level occupancy, collision, same-SID P/N/C; admission; Stage3 frozen protocol; report `test_R@10` and decode statistics. | Stage2/Stage3 artifacts |
| C6 | Commit, logs, small example, non-degenerate evidence; archive per CLAUDE.md §6b. | commit + R2 |

## Mechanism modification scope

| Allowed | Not allowed |
|---|---|
| New candidate tree `TIGER_2018_finehop_rq`; `finehop.py`; call-site replacement of the behaviour loss; mechanism tests; the offline full-support graph evidence under `results/research/issue376/` | `model/` semantics (except the explicit `random_state=42` reproducibility line copied from the prior issue), Sinkhorn, hard assignment, trainer paths/ports/launch, Stage3 source, admission tooling, `tools/`, `assets/` |
