# Issue #288 — REPORT (cumulative)

All numbers are the frozen #277 evaluation of the round's **own checkpoint-bound export** (57,439
validation rows; the last-history anchor vs the true target; the legal uniform negative population).
Thresholds: P > 0.08097285816257246, N < 0.008752316503966327, C < 0.1511367795989751 on one export.

| round | arm | the single main change | P | N | C | thresholds |
|---|---|---|---|---|---|---|
| R01 | `TIGER_sameanchor_finalq_rq` | the pair construction: the #274 outer pairs → the **same-anchor** pairs, keeping the final hard `q` | **0.08194780549800658** | 0.009817290481916674 | 0.16207752064098913 | P |
| ref | R2 (#274) | — | 0.0783613920855168 | 0.008752316503966327 | 0.1511367795989751 | — |
| ref | R3 (#274 cover) | — | 0.08097285816257246 | 0.00901661164455637 | 0.1543498596819457 | — |
| ref | TIGER (no ranking) | — | 0.09253294799700552 | 0.011456922353416539 | 0.16927644690283483 | P |

## R01 — the same-anchor pairs on the final hard q

*The diagnosis that motivated it* (`DIAGNOSIS.md`): the in-bucket behavioural purity is 0.333–0.354
across the five frozen exports (the measured ceiling on P), and the curvature's within-stratum
AUC (0.7291) is below the degree-sum control (0.8707) — the curvature screen is a scale proxy.

*The measured result*: P 0.081948 (pass), N 0.009817 (fail), C 0.162078 (fail); the in-bucket purity
0.34958, the unshared related pairs 95.46 %, the L1 bucket mean/median/max 231.9/216/548.  The
training path verified the intent: **the pair gradient reaches the three codebooks**
(0.080/0.085/0.081) and not the encoder; the reconstruction↔pair cosine 0.079; λ = 2.112e-06
(the 2 % encoder-free budget).

**Round verdict: 1 of 3.** The same-anchor construction does raise P (R2 +0.0036, R3 +0.0010) —
H73 stays SUPPORTED — but the final-`q` form did **not** preserve R2's N/C when the pairs changed
(H74 REFUTED): the C (0.162078) is worse than even #287's same-anchor + L1 arm (0.158376). The pair
construction therefore owns the P/N/C *shape*: the #274 outer pairs give the best N/C, the
same-anchor pairs the best P. This is the knowledge R02 uses.

## R02 — the gradient budget (2 % -> 10 %) — REFUTED

*The measured result*: P 0.084368 (pass), N 0.010086 (fail), C 0.157970 (fail); the in-bucket purity
0.35031, the collision-weighted bucket size 234.9, the max 551.  The 10 % budget **coarsened** the
partition (N 0.009392 -> 0.010086, C 0.150933 -> 0.157970 against the 2 % form) without raising the
purity, so H75 is REFUTED.  With the TIGER (0 % budget, C 0.169276) and the 2 % form (C 0.150933),
the C-vs-budget curve is non-monotone with its optimum near 2 %: the budget is not the lever.

## R03 — the end-phase schedule (2 % -> 10 % over the last 20 %) — REFUTED

*The measured result*: P 0.082418 (pass), N 0.009789 (fail), C 0.159312 (fail); the in-bucket purity
0.34987, the collision-weighted bucket size 236.0 (the 2 % form's 223.7), the max 586.  The end-phase
ramp **coarsened exactly like the flat 10 %** (R02), so the final-epoch drift is not addressable by
the schedule direction and H76 is REFUTED.  Together with R02 the measured pair-force curve is
0 % -> N 0.011457 / C 0.169276 (TIGER), 2 % -> 0.009392 / 0.150933 (the #287 R1 form), 10 % (flat or
end-phase) -> 0.010086-0.009789 / 0.157970-0.159312: **the 2 % strict form is the force optimum.**

## R04 — the supervision position: the L2 prefix (q = c1 + c2) — REFUTED

*The measured result*: P 0.082505 (pass), N 0.009703 (fail), C 0.154350 (fail); the in-bucket purity
0.34844, the collision-weighted bucket size 225.7.  The level axis is **not monotone and the L2 prefix
is dominated by the L1 codeword**: the L1 (#287 R1: P 0.083532, N 0.009392, C 0.150933) beats the L2
on N and on C at a higher P; the final q keeps the only N at the ceiling (0.008752) but the weakest P
(0.078361).  No level gives the L1's C together with the final-q's N — H77 REFUTED.  The complete
level curve: L1 (the best P and C) -> L2 (the worst N/C) -> final q (the best N, the worst P).

## R05 — the sampling: the pattern-stratified sampler (pre-registered)

*The change*: the sampling axis.  The frozen #274 index has 6 direction patterns with the counts
516-9,683 (an 18.8x range): the uniform sampler spends 36 % of every step's 256 groups on one
structural role and 1.9 % on another.  R05 splits every step's groups equally across the observed
patterns (the rare roles get equal coverage); everything else is the #287 R1 form (the L1 selected
codeword, the 2 % budget, the margin 0.2529585361480713, 256 groups, the 200-step ramp).

*The falsifiable prediction*: P > 0.080973, N < 0.008752, C < 0.151137; the in-bucket purity above the
0.3542 measured maximum, and the mechanism diagnostics must show the rare-pattern coverage in the
step samples (the sampler test asserts the coverage on synthetic strata).


*The change*: the level axis, the only un-swept direction.  The final q (all three levels) gave the
best N (R2 0.008752) but the weakest P (0.078361); the L1 codeword gave the best P (0.083532) at
N 0.009392; the acceptance point (P > 0.080973, N < 0.008752) lies between them.  R04 ranks the
**L2 prefix q = c1 + c2** on the #274 strict index at the 2 % budget, the frozen margin
0.021722950041294098 (`MARGIN_R04.json`, the median gap on the L2-prefix codewords).

*The falsifiable prediction*: P > 0.080973, N < 0.008752, C < 0.151137; if the level axis is
monotone, the L2 point must fall between the final-q and the L1 points, and the acceptance is
reachable only if the curve bows; a monotone L2 point below the N ceiling with P above the R3's would
be the first passing candidate.


*The change*: the #287 R1 form (the #274 index, the L1 selected codeword, the 2 % base budget, the
frozen margin 0.2529585361480713, 256 groups, seed 42, batch 4096) with a **frozen schedule**: the
pair weight keeps the 200-step warm-up, then at 80 % of the 18,000 steps begins a linear ramp to 5x
(2 % -> 10 % of the reconstruction gradient) at the final step.

*The evidence*: every #287/#288 run's mid-training collision (0.129-0.142) was better than its
final-epoch export (0.15-0.16); the final-epoch optimisation drifts the partition coarser, and the
protocol exports that end state.  R02 proved a *flat* 10 % coarsens from the start; R03 tests the
same strength confined to the end phase, so the early partition forms undisturbed.

*The falsifiable prediction*: N < 0.008752 with P > 0.080973 and C < 0.151137; the diagnostics must
show the end-phase collision below the 2 % form's final 0.150933 while P holds; if the end-phase
ramp coarsens like R02, the drift is not schedule-addressable and R04 changes the margin selectivity.


*The change*: the #274 strict index + the **L1 selected codeword** supervision (the #287 R1 form,
the only arm that passed P **and** C simultaneously: P 0.083532, C 0.150933, N 0.009392) with the
**gradient budget raised 2 % → 10 %**.  Everything else frozen (the #274 margin 0.2529585361480713,
the 256 groups, the 200-step ramp, the final-q... no: the L1 codeword, the protocol).

*The evidence*: the measured L1 assignment change rate after the first step was 0.85 % (a weak
force), and the in-bucket purity has stayed ~0.35 under five mechanisms — the pair term is too weak
to reshape the partition; the budget is the one legal knob never varied in #287.

*The falsifiable prediction*: N must fall below 0.008752 while P stays above 0.080973 and C below
0.151137; the mechanism diagnostics must show an L1 assignment change rate materially above 0.85 %
and the purity above 0.354; if N instead rises with C, the budget strengthens the coarsening and R03
must change the schedule or the margin selectivity.
