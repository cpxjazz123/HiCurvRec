# Issue #342 — RUN_LOG

## Frozen issue identity

- issue #342, "Stage2–Stage3: align encoder midpoint deviations with local behavior-graph geometry"
- body sha256 `dd606b7ecee89650ff852d16b1a993c68e77343bb70d4ffc335f3f761a4ca2b2`, 3,396 chars
- frozen at 2026-11-30; `ISSUE_BODY.md` holds the verbatim body.

## INFRA_MODE = FROZEN

The issue authorizes only the mechanism (a new Stage2 candidate); no public-infra sentence exists.
Public components (tools/iteration, tools/research/stage2, the Stage3 entry, assets/) are read-only;
the new quadruple data file lives under `results/research/issue342/` as mechanism training data.

## Training decision: REQUIRED

The acceptance metric (paired test Recall@10 of the real-target arm vs the permuted control, the
user-bootstrap CI, and the vs-native baseline) can only be produced by new weights. The issue also
fixes the protocol: 2018 only, seed 42, Stage2 full 1000 epochs, frozen Stage3.

## Acceptance checklist (verbatim requirements)

| id | requirement |
|---|---|
| C1 | Quadruples (A,M,B,C) pre-selected only from the frozen 2018 training graph; B,C = two neighbours of M; A ≠ M; Δ_graph from the frozen training-graph shortest paths; Δ_d = d(A,M)² + d(B,C)²/4 − [d(A,B)²+d(A,C)²]/2; record reference-point geodesic-midpoint status and the target coverage |
| C2 | A pre-quantization Encoder auxiliary loss; training-data-derived normalization scales frozen on both sides; Huber on the normalized deviations; model/sampling/codebook/SID export/Sinkhorn cost from the baseline |
| C3 | Control: item-identical quadruples, loss, normalization, gradient path and weight schedule with the graph targets permuted within matched layers (co-occurrence strength, endpoint degrees, local topology; seed 42; per-layer distribution preserved); record permutable coverage and target differences |
| C4 | Pre-training: zero-coefficient native loss/gradient; real code path, shapes, data isolation; hand-computed graph deviation; permutation's directional gradient response |
| C5 | Pre-registered real-time auxiliary Encoder gradient cap + near-zero native-gradient fallback (#312/#313); monitor per-stage gradient share, codebook occupancy, quantization error, collisions |
| C6 | Post-training: reload checkpoint; verify activation, ablation, SID hash, non-degeneracy; held-out quadruple alignment error (pre- and post-quantization); #277 same-SID per-layer P/N/C |
| C7 | Each formally admitted SID: frozen 2018 Stage3 protocol, seed 42; checkpoint/SID binding, full predictions, stepwise beam |
| C8 | Main metric: paired test Recall@10, real vs permuted, pre-registered user-bootstrap 95% CI lower bound > 0; vs-native gain reported separately; if confirmatory, a frozen multiple-comparison correction; reconcile L1 rank/beam, conditional L2/L3, first drop, full SID, item Top10; close with implementation/activation/effect/limitations |

## Frozen inputs

|input|sha256|
|---|---|
|frozen baseline tree|`stage2_RQ-VAE/baseline/TIGER_2018_beh_rq` (ARM C, R@10 0.1035847)|
|beh_rq Stage2 checkpoint|`_runs/stage2_dcb…/TIGER_2018_beh_rq/result/rqvae_best.pth`|
|training graph|`tools/graph_infra/behavior_graph_2018.load()` over the 2018 train split|
|train/test parquet|`results/stage0_build_parquet_2018/`|
|item embeddings|`stage1_GeneEmbedding/output_2018/sentence_t5.npy`|

## Mechanism scope

One new Stage2 candidate tree (`stage2_RQ-VAE/TIGER_2018_midpoint_rq`) + its permuted-control copy
(`TIGER_2018_midpointP_rq`), a frozen quadruple file pair under `results/research/issue342/`, the
mechanism module and its tests. No changes to `tools/`, `baseline/`, `assets/`, the Stage3 entry.

## Infra checkpoints

1. Start: archive of the 50 previous top-level trees (commit `d2300a577`) per CLAUDE §90 / skill §1.0a;
   the top level now holds `baseline/`, `_archive/` and (after the copy) the two new arms.
2. Pre-dispatch: to record after the pretraining gate.
3. Pre-close: to record.

## Stage2 runs (seed 42, 1000 epochs, four-card DDP)

| arm | run_id | checkpoint sha256 | collision | stage2_metrics |
|---|---|---|---|---|
| midpoint | `stage2_2a20131802a04fae9ac1a0df447ec23f` | `6e877c21…` | 0.0616 | `2bd03dae…json` |
| midpointP | `stage2_684221e9314a4a2195bcd71f6b6ffb88` | `df7c0d46…` | 0.0547 | `62a3611a…json` |

The smoke gate passed for both (the real one-epoch entry + the export; the behaviour graph N/A; the
collisions 0.0387/0.0385 in the smoke, the full-run collisions above). The auxiliary fired in every
epoch (the metrics records `aux_loss`, `aux_scale`, `aux_grad`, `native_grad`); the real-time cap
bound (`aux_scale` ≈ 1e-3, i.e. the capped gradient = 10 % of the native encoder gradient).

Layered records (CLAUDE §63, `stage2_metrics_342.py`; the L1 hard ER, the pos/neg prefix hit, the
distinct prefixes, the collision, the refinement gain, the conditional G3):

| arm | L1 hard ER | L3 collision | L3 gain (bits) | cond G3 (bits) | L1 pos prefix | L1 neg prefix |
|---|---|---|---|---|---|---|
| midpoint | 42.46 | 0.0616 | 1.4316 | 1.2913 | 0.2057 | 0.0214 |
| midpointP | 52.16 | 0.0547 | 1.3251 | 1.1997 | 0.1800 | 0.0167 |

## Post-training (C6, `posttrain_342.py`, the 19,764 held-out quadruples)

| arm | MAE pre-quant | MAE post-quant | corr pre/post | encoder Δ vs baseline | P_L1 / N_L1L2 / C_full |
|---|---|---|---|---|---|
| baseline_beh | 1.0795 | 1.0753 | 0.0479 / 0.0552 | — | 0.1480 / 0.0532 / 0 |
| midpoint | 1.3913 | 1.3268 | 0.0481 / 0.0546 | 0.0409 | 0.2057 / 0.0563 / 0 |
| midpointP | 1.3902 | 1.3355 | 0.0444 / 0.0475 | — | 0.1800 / 0.0557 / 0 |

The frozen normalization is the baseline encoder's scale, so the baseline's MAE is scale-matched by
construction; the two new arms are indistinguishable from each other on the held-out alignment
(1.3913 vs 1.3902, correlation 0.048 vs 0.044) — the auxiliary's target alignment did not separate
the real and permuted targets at the held-out level. The activation is verified (the metrics), the
effect is measured; the Stage3 comparison decides the formal verdict.

## Stage3 (frozen protocol, seed 42)

| arm | DDP generation | DDP R@10 | reproducible generation (single-GPU test-only) | R@10 | decode trace |
|---|---|---|---|---|---|
| midpoint | `Nov-30-2026_16-04-13` | 0.097489 | `Nov-30-2026_16-15-53` | **0.097651** | rank_mismatches 0 |
| midpointP | pending | — | pending | — | — |

The DDP evaluation's per-row ranks are not reproducible by the single-GPU replay
(1,035/24,772 mismatches, the bf16/batch-shape effect established in #341), so the formal
reproducible record is the single-GPU test-only evaluation of the same checkpoint; its decode trace
reproduces the archived ranks exactly (0 mismatches). The two R@10 values differ by 1.6e-4, i.e. the
batch-shape effect, not a different model.

R2: the candidate archived as `r2:genrec/134/` (the five pieces at the test-only generation).
