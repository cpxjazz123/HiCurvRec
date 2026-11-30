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
