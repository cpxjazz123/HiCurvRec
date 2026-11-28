## #288 R03 result — the end-phase ramp coarsens like the flat 10 %: the force optimum is 2 % (1 of 3)

R03 (`stage2_RQ-VAE/TIGER_l1_endsched_rq`: the #287 R1 form with the frozen schedule
`pair_scale = min(1, step/200)·(1 + 4·max(0, (step − 0.8T)/(0.2T)))`, T = 18,000 steps) judged on its
own checkpoint-bound export with the frozen #277 evaluator:

| metric | R03 | the 2 % form (#287 R1) | threshold | verdict |
|---|---|---|---|---|
| P | 0.0824178693918766 | 0.08353209491808701 | > 0.08097285816257246 | **PASS** |
| N | 0.009788592884490977 | **0.009391703948852751** | < 0.008752316503966327 | FAIL |
| C | 0.1593118314556473 | **0.15093342010005284** | < 0.1511367795989751 | FAIL |

SID sha256 `91e695e896c934785b850d25ad68860c81514145fdf6e02c790a308395a05234`; the record is
`results/research/issue288/results/R03.json`.  The end-phase ramp coarsened exactly like R02's flat
10 % (the collision-weighted bucket size 223.7 → 236.0, the purity 0.34987): **the final-epoch drift
is not addressable by the schedule direction** (H76 REFUTED).

**The measured force curve** (the same #287 R1 form, only the pair force changes):

| pair force | P | N | C |
|---|---|---|---|
| 0 % (frozen TIGER) | 0.09253294799700552 | 0.011456922353416539 | 0.16927644690283483 |
| **2 % strict** | 0.08353209491808701 | **0.009391703948852751** | **0.15093342010005284** |
| 10 % flat (R02) | 0.08436776406274482 | 0.01008638602930207 | 0.1579696587627608 |
| 2 %→10 % end (R03) | 0.0824178693918766 | 0.009788592884490977 | 0.1593118314556473 |

The force axis is exhausted: **2 % is the optimum** and no force change reaches N < 0.008752.

## R04 — pre-registered: the supervision position (the L2 prefix q = c1 + c2)

The only un-swept axis is the level.  The final q (R2) gives the best N (0.008752) but the weakest P
(0.078361); the L1 codeword gives the best P (0.083532) at N 0.009392; the acceptance point lies
between them.  R04 ranks the **L2 prefix** on the #274 strict index at the 2 % budget with the frozen
margin 0.021722950041294098 (`MARGIN_R04.json`, the median gap on the L2-prefix codewords; 26,583
pairs).  The tests: 24 deterministic tests (the prefix sum, the two-codebook gradient routing, the
frozen margin) and the mutation suite.

Falsifiable prediction: P > 0.080973, N < 0.008752, C < 0.151137.  A monotone level axis puts the
L2 point between the final-q and the L1 points; only a bowed curve crosses the acceptance.
