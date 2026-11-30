# Issue #343 — DIAGNOSIS

## Phenomena

- #342: the real-target midpoint auxiliary candidate reached R@10 0.097651, below the frozen
  beh_rq baseline (0.103585); its L1-beam advantage (+6.8 pp) held only against the permuted
  control, not against the baseline. The held-out graph alignment did not separate the arms.
- #340/#341: the loss-side hard-negative levers did not move the recall.

## Competing explanations for the #342 shortfall

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | The full-strength behavior contrast term (0.20 from epoch 500) competes with the new auxiliary and suppresses the useful structure the geometry signal would otherwise carry. | #342: the candidate's L1 retention rose but the conditional L2 fell; the behavior term dominates the encoder's late training. | UNTESTED |
| H2 | The midpoint auxiliary itself is too weak / mis-targeted at this stage; the behavior weight is irrelevant. | #342: the held-out alignment did not separate the real/permuted targets; the cap `aux_scale`≈1e-3. | SUPPORTED (partially) |
| H3 | The pipeline's batch-shape variance bounds the resolution; nothing at this scale is distinguishable. | #342: the DDP vs single-GPU evaluation difference on one arm (−0.0018) is the same order as the paired effect (+0.0019). | SUPPORTED |

## The six pre-dispatch questions

1. **Problem**: whether a moderate reduction of the behavior contrast (75 % of its plateau, fixed
   start→end) lets the midpoint supervision retain more useful structure and improve the final
   recommendation over the frozen baseline.
2. **Evidence**: #342's candidate was below the baseline while its L1 retention rose; the behavior
   term's late dominance (0→0.20 ramp) is the plausible competitor for the encoder's capacity.
3. **Mechanism**: lowering the behavior weight to 0.15 from the start gives the encoder-only
   midpoint auxiliary a larger relative share of the training signal; the geometry target may then
   shape the latent without fighting the contrast term.
4. **Substantive difference**: one controlled scalar/schedule change on the #342 configuration; the
   graph machinery, cap, data, model and budget identical; the formal comparison is the frozen
   baseline.
5. **Judgement metric**: the user-paired test Recall@10 vs the frozen baseline with the 95 % CI lower
   bound > 0; the stepwise reconciliation; the pre-registered rule.
6. **Knowledge if it fails**: whether the behavior-term strength is a relevant lever for the final
   recall at all (the candidate-vs-baseline comparison), and whether the geometry supervision is
   separable from the contrast strength (it is not, by design — the issue accepts the joint reading).

## Known constraints

- One candidate, one seed, 2018 only; the frozen baseline is reused; the attribution to the behavior
  reduction vs the auxiliary is not separable (the issue states this).
