# Issue #347 — RUN_LOG

## Frozen identity

- issue #347, "Stage2–Stage3: fuse original and triangle-supernode GGNNs before quantization (MSERS-inspired)"
- body sha256 `ea923085f29343202781f941e19e38f93425ddafea513cd58da7c4672e8d6b91`, 1,030 chars
- frozen at 2026-11-30.

## INFRA_MODE = FROZEN

Only the candidate mechanism + its tests; the frozen baseline/framework/Stage3 entry/assets read-only.
The augmented-graph supernode data is mechanism data under `results/research/issue347/`.

## Training decision: REQUIRED

One candidate (the frozen beh_rq protocol + the only added dual-graph GGNN before the quantiser),
2018, seed 42, 1000 epochs; the only formal control = the archived beh_rq/dcb (R2 123); no baseline
retraining, no extra training groups (the read-only supernode-off intervention is not a group).

## Acceptance checklist

| id | requirement |
|---|---|
| C1 | The original item behaviour graph from the 2018 training interactions only (the direction and weights kept); the augmented graph = the original + one supernode per pre-fixed-rule closed triangle, bidirectional to the three members; the dedup rule and the neighbour sampling budget fixed before the construction |
| C2 | The same pre-quantisation item vector enters two GGNNs: the original branch aggregates along the behaviour edges; the augmented branch receives both the original edges and the supernode messages (≥1 item→supernode→item propagation); the two outputs are concatenated, projected to the original quantisation dimension, added as a residual to the original item vector, then the RQ-VAE; only the real items get SIDs, the supernodes are propagation-only |
| C3 | The native behaviour positives/negatives, the loss, the codebook updates, the SID export and the Sinkhorn assignment cost kept; only the dual-graph encoding added; no #346 triangle-completion loss; the validation/test behaviour never used in the construction |
| C4 | Pre-training: the hand-computed small graph (the supernode connections, message passing, direction, shapes, both branches' gradients) |
| C5 | After export, the reload on the same checkpoint with the supernode messages switched off (read-only) — the affected items' quantisation inputs/SID changes recorded; the model/SID hashes, the P/N/C, the codebook occupancy, the collision; the triangle members vs the frequency/degree-matched items' L1/L2 prefix sharing |
| C6 | Stage3 on the same SID, the frozen 2018 protocol, seed 42; the per-user paired R@10 vs the archived baseline and its 95 % CI |
| C7 | The stepwise beam history (the correct L1 retention, the L2/L3 survival given the correct prefix, the first drop, the full SID, the Top-10); the Stage2 structure metrics + the Stage3 decode history explain the gain/loss as the basis for the next experiment |
| C8 | Report the mechanism implementation, the activation and the recommendation separately; the comparison is for the whole dual-graph encoding, not attributable to the supernodes/extra GGNN params/curvature |

## Infra checkpoints

1. Start: archive the #345 tree per §1.0a, then copy the frozen baseline.
2. Pre-dispatch: the pretraining gate.
3. Pre-close: the final comparison.

## Run 1 — stage2_843aeb2b2294464eb005063ccc65ee64 (2026-11-30)

- 1000 epochs finished in 223 s on the single visible A100 (global batch 4096, ramp 500->1000, behaviour weight 0.2).
- Trainer-exported SID (`item_sids.trainer.json` / `sids_for_hgrec.npy`): three-code collision 0.01078 (9815/9922 distinct), L1 158 codes.
- The framework's checkpoint-bound re-export (`export_check`) rebuilt the arm from `model/` only and dropped the
  out-of-model fusion, rewriting `item_sids.json` from the raw stage-1 table: three-code collision 0.66559
  (3318/9922 distinct).
- `sid_quality` (the Stage 3 gate) refused on that published table: `three-level collision 0.665592 is not below 0.40`.
  No waiver requested; the run does not enter Stage 3.
- Diagnosis: engineering fault, not a mechanism result. The mechanism's input transform lived in the trainer
  (`dugraph.DualGraphFusion` outside `RQVAE`), so the checkpoint could not reproduce the export that CLAUDE.md §66
  makes framework-owned.
- Fix (regression test `test_checkpoint_reproduces_the_fused_table`): the fusion moved into `model/dugraph.py` and
  is owned by `RQVAE` (`self.fusion`, `fuse()`), `get_indices()` fuses the raw table internally, and the trainer
  calls `raw_module.fuse(...)` for the train/eval/export paths. The fusion weights are now part of `state_dict`.

## Run 2 — stage2_1f2f12b7ae99433d9c9dd58ddde855f9 (2026-11-30, post-fix)

- Smoke: PASS (entry collision 0.007962 after one epoch).
- 1000 epochs (single card, global batch 4096, ramp 500->1000, behaviour weight 0.2); trainer three-code collision 0.013505 (9788/9922).
- Checkpoint-bound re-export (`export_manifest.json`): `same_l3 = 1.0`, `tokens_match = true`, `original_differing_items = 53`
  (the in-memory vs fresh-load near ties), table rewritten from the checkpoint; the fusion now reproduces inside `RQVAE`.
- `sid_quality`: ALLOW - collision 0.0135 < 0.40; quantisation error 0.248 (warning, above the 0.100 band),
  effective rank 6.77 (limit 8.0). No waiver.
- §63 layered record: `results/stage2_RQ-VAE/TIGER_2018_dugR_rq/stage2_metrics/cf05f506...json`
  (L1 hard ER 137.09, distinct trigrams 9788, refinement gain 0.556 bits, conditional G3 0.526 bits,
  L1 positive prefix hit 0.1441 vs negative 0.00614).
- Stage 3 dispatched: `stage3_start` -> variant `TIGER_2018_dugR_rq`, single-card branch, frozen protocol verified.

## Stage 3 — TIGER_2018_dugR_rq (2026-11-30)

- Frozen protocol: 150 epochs, beam 20, seed 42, single card (world_size 1, train batch 4096), NO_EVAL, final test only.
  Wall 1182 s (training 6.6 s/epoch after torch.compile warmup; first epoch 1:53 including compilation).
- `test_final.json`: n_eval 24,772, `test_recall@5` 0.065760, `test_recall@10` **0.078839**,
  `test_ndcg@5` 0.056714, `test_ndcg@10` 0.060915. SID sha `cf05f506...`, stage2 run `stage2_1f2f12b7...`.
- Absolute admission threshold (CLAUDE.md §25, test_R@10 > 0.065): PASSED.
- Paired comparison against the frozen 2018 Euclidean behaviour baseline `TIGER_2018_beh_rq`
  (`ANALYSIS_347.json`, 24,772 rows, user bootstrap 2,000 draws):
  candidate 0.078839 vs baseline 0.103585, delta **-0.024746**, net hits -613 (cand_only 480, base_only 1093),
  95% CI [-0.027935, -0.021516]. Pre-registered rule (CI lower bound > 0) **FAILS**.
- Verdict: the triangle-supernode dual-graph fusion significantly degrades next-item recall against the frozen
  baseline; it is a negative result for graph-side propagation into the quantiser input, not a win.
