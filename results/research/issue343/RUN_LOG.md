# Issue #343 — RUN_LOG

## Frozen issue identity

- issue #343, "Stage2–Stage3: reduce behavior contrast to 75% with graph midpoint supervision"
- body sha256 `b4122c8849c6af224392f58968643875b5060ab3b8af9edc7f5c49f9ce45f9be`, 1,006 chars
- frozen at 2026-11-30; `ISSUE_BODY.md` holds the verbatim body.

## INFRA_MODE = FROZEN

The issue authorizes only the single candidate; no public-infra sentence. Public components are
read-only; the new tree is copied from the #342 candidate configuration (the frozen baseline +
the midpoint auxiliary) with the single controlled change.

## Training decision: REQUIRED

The acceptance (the candidate vs the frozen beh_rq baseline, user-paired test Recall@10, the
bootstrap CI lower bound > 0) needs new weights. One candidate only: 2018, seed 42, 1000 epochs;
the frozen baseline is reused, never retrained; no other arms/ablations/permutation groups.

## The single intervention

From the #342 real-target candidate (`TIGER_2018_midpoint_rq`), only the behavior-contrast weight
changes: `BEHAVIOR_WEIGHT_MAX` 0.20 → **0.15** (75 % of the original plateau) and the schedule is
**fixed from the training start to the end** (`behavior_weight(epoch) = 0.15` for every epoch, the
0→0.20 ramp removed). The graph targets/quadruples/normalization/aux coefficient/10 % cap/near-zero
fallback are byte-identical to #342; the model/init/data/budget/codebook/Sinkhorn are unchanged.

## Acceptance checklist (verbatim requirements)

| id | requirement |
|---|---|
| C1 | The single change: the behavior term at 75 % of the original value, fixed start→end; every other loss/sampling per the #342 spec |
| C2 | Pre-training on a fixed batch: the behavior contribution = 75 % of the original; the sampling/losses unchanged; the real aux gradient cap and data isolation verified |
| C3 | Training records: the behavior and auxiliary gradients, codebook occupancy, collisions, quantization error |
| C4 | Post-training reload: the controlled intervention, held-out graph-target alignment (pre/post quantization), #277 same-SID P/N/C + per-layer retention, checkpoint/SID hashes |
| C5 | Stage3 frozen 2018 protocol, seed 42; pre-check the archived baseline's checkpoint/SID/predictions/beam and protocol comparability; differences recorded, no baseline retraining |
| C6 | Main: candidate vs the baseline user-paired test Recall@10, 95 % CI lower bound > 0; if unadmitted/incomparable, mark NOT_TESTED/INCOMPARABLE without bypassing |
| C7 | Save the stepwise beam and predictions; reconcile the correct L1 rank/beam, conditional L2/L3, first drop, full SID, Top-10 on the same rows |
| C8 | Report implementation/activation/alignment/SID/recommendation separately; the formal comparison answers whether the candidate exceeds the baseline; attribution to the behavior reduction vs the graph auxiliary is not separable; close empirically |

## Infra checkpoints

1. Start: archive the two #342 trees under `_archive/` per §1.0a, then copy the new candidate.
2. Pre-dispatch: the pretraining gate evidence.
3. Pre-close: the final comparison.

## Stage2 (the single candidate, seed 42, four-card DDP, 1000 epochs)

- run_id `stage2_f49363de11b642d1b0740eaaa623deb6`; the smoke passed (the entry collision 0.0397,
  the behaviour graph N/A); the full-run collision **0.042330** (raw_unique 9,502/9,922).
- the behavior weight is verified in every recorded epoch (`behavior_weight` = 0.150); the auxiliary
  fired every epoch (`aux_loss` ≈0.6–1.1, `aux_scale`≈1e-3, i.e. the 10 % cap binding; `aux_shifted`=1).
- the layered record (§63): L1 hard ER 63.58; L3 collision 0.0424; L3 refinement gain 1.090 bits;
  conditional G3 0.9947; L1 pos/neg prefix hit 0.1728/0.0154.
  File: `results/stage2_RQ-VAE/TIGER_2018_midpt75_rq/stage2_metrics/207f249b…json` (reused by the
  stage3_start layer-record check, PASS).
- SID quality at the Stage3 gate: collision 0.0424 < 0.40; quantisation error 0.0970 (in band);
  effective rank 8.33 (WARNING above the 8.0 diagnostic limit, recorded, not a gate).
