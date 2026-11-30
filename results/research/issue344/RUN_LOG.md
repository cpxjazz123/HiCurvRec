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
