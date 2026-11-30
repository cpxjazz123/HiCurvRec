# Issue #344 — RUN_LOG

## Frozen issue identity

- issue #344, "Stage2–Stage3: replace binary behavior contrast with directed soft transition distillation"
- body sha256 `8b7ce88673ba8dede4b4b00f666a1551c5a82b2bed9d13ee132ad72a096d157a`, 1,306 chars
- frozen at 2026-11-30.

## INFRA_MODE = FROZEN

Only the candidate mechanism + its tests; the public framework/Stage3 entry/baseline/assets are
read-only. The frozen transition counts/candidates are mechanism training data under
`results/research/issue344/` (not a public asset).

## Training decision: REQUIRED

The acceptance (the candidate vs the frozen beh_rq/dcb user-paired test Recall@10, the bootstrap CI
lower bound > 0) needs new weights: one candidate, 2018, seed 42, 1000 epochs; the frozen baseline is
reused (R2 123, SID `a4aae887…`), never retrained; no other arms.

## Acceptance checklist

| id | requirement |
|---|---|
| C1 | From the frozen beh_rq protocol, replace the binary behavior contrast with a directed next-item soft-distribution CE; the counts from the same 2018 training sequences' adjacent events; smoothed, normalized within each anchor's legal candidate set; multiple observed successors keep their relative weights; the candidates cover the actual successors + legal denominators; record the truncated retained target mass, coverage, smoothing fallback |
| C2 | The student uses the quantized representation's existing differentiable proxy with **independent source/target projections** for the directional logits; report the actual gradient paths (Encoder/codebook); no silent switch to the pre-quantization representation; the scoring head is training-only |
| C3 | Pre-training freeze of counts/candidates; fixed-batch checks: count direction, probability sum = 1, forward/reverse different scores for the same pair, soft-target directional intervention, data isolation, the loss's real gradient paths; with the behavior term off, the native reconstruction/quantization path identical |
| C4 | One candidate; the only formal control = the archived beh_rq (R2 123); reuse its checkpoint/SID/predictions/trace; protocol/identity check before the run; no baseline retraining |
| C5 | Post-training reload: SID hash, actual activation, occupancy/collision/non-degeneracy; #277 same-SID P/N/C + layer retention; held-out event-level transition ranking/NLL/Top-K on the quantized representation; if the baseline lacks the same measure, mark NOT_AVAILABLE |
| C6 | Stage3 frozen 2018 protocol, seed 42 after admission; the primary = the candidate vs the frozen baseline's user-paired test Recall@10, 95 % CI lower bound > 0; predictions/stepwise beam/config/identity saved; the per-sample reconciliation; the L2 common sample (both models keep the true L1) |
| C7 | Report implementation/activation/transition retention/recommendation separately; the single candidate vs the baseline for the whole soft-target replacement; no attribution split; close empirically |

## Infra checkpoints

1. Start: archive the #343 tree per §1.0a, then copy the frozen baseline.
2. Pre-dispatch: the pretraining gate evidence.
3. Pre-close: the final comparison.

## Pre-dispatch gate (recorded)

- The transition data: `transitions_344.npz` (the train sha `813b24be…`; 787,719 directed pairs,
  107,900 distinct, 9,868 anchors, top-512 denominator, 20,000 held-out pairs from the 10 % held-out
  users; the counts never read the valid/test splits).
- The tests: 11/11 pass — the q sum = 1, the counts direction, the head asymmetry, the soft-target
  directional intervention, the reported gradient paths (the encoder + the training-only head
  receive gradients; the STE proxy carries none into the codebook; the native quantisation loss
  does), the zero-weight native schedule (`behavior_weight(0) = 0`, (1000) = 0.20), and 6 mutations
  each caught by the named assertion (`MUTATIONS_344.md`).

## Stage2 (the single candidate, seed 42, four-card DDP at dispatch, 1000 epochs)

- run_id `stage2_fea5c5e9284d4806b5d8783cc1e5f366`; the smoke passed (entry collision 0.0387,
  behaviour graph N/A); the full-run collision **0.232816** (raw_unique 7,612/9,922) — admissible at
  the §89 gate (<0.40) but far above the baseline's 0.0432.
- the soft term ran every epoch from epoch 501 (the frozen ramp): the soft CE ≈ 6.95, the batch
  candidate set ≈ 1,648 items, the retained target mass 0.695, the coverage (all successors in C)
  0.026, the smoothing share 1.6e-5 — recorded per the C1 requirement (the batch-shared candidate
  set truncates ~30 % of the target mass; the corresponding q rows are renormalised).
- the layered record (§63): L1 hard ER 6.03; L3 collision 0.2328; refinement gain 5.183 bits;
  conditional G3 4.612; L1 pos/neg prefix hit 0.4076/0.1460 (the highest positive prefix hit of all
  arms, but the coarse-code concentration is extreme).
- SID quality at the Stage3 gate: collision 0.2328 < 0.40; quant error 0.0696 (in band); effective
  rank 4.96 (below the 8.0 diagnostic limit).

## Stage3 (single card; the host changed from four cards to one before this run)

The stage3_start selected the single-card branch (the documented §19d0b deviation: the training
batch 4096/process vs the four-card 16,384; the inference batch 512). The frozen protocol constants
(150 epochs, beam 20, seed 42) verified. The archived baseline (beh_rq, R2 123) ran on the
four-card layout: the layout difference is recorded as a comparability caveat (the issue's C5).

## Stage3 (single card) and the primary comparison

The generation `Nov-30-2026_17-56-52` (the single-card branch; the frozen protocol constants verified)
reached **R@10 0.080979** (n_eval 24,772); the decode trace reproduces the archived ranks exactly
(rank_mismatches 0 — the single-card generation is its own reproducible record). R2
`genrec/137/` holds the five pieces.

Primary (candidate vs the frozen beh_rq, SID `a4aae887…`, generation `19-23-18`): Δ **−0.022606**,
net −560 hits (484 candidate-only / 1,044 baseline-only), the user-block bootstrap 95 % CI
**[−0.025513, −0.019417]** — the pre-registered lower-bound rule fails; the candidate is far below
the baseline.

Stepwise (the reproducible traces): the candidate's true L1 in beam **0.9999** (the coarse code
collapsed: 97 % of the items share a few L1 codes) vs the baseline's 0.5109; the conditional L2
0.3039 vs 0.1737; the L2 on the common sample (both keep the true L1, 12,655 rows) **0.4447 vs
0.3399**; the full SID in final 0.096 vs 0.1247; the Top-10 0.081 vs 0.1036. The first drop:
step1 2 vs 12,117; step2 17,241 vs 8,353; step3 4,740 vs 995.
