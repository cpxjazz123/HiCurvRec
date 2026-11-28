## #288 R04 result — the L2 prefix is dominated by the L1 codeword: the level axis is exhausted (1 of 3)

R04 (`stage2_RQ-VAE/TIGER_l2prefix_rq`: the #274 strict index, the 2 % budget, the ranking on the
**L2 prefix q = c1 + c2**, the frozen margin 0.021722950041294098) judged on its own checkpoint-bound
export:

| metric | R04 | L1 (#287 R1) | final q (R2) | threshold | verdict |
|---|---|---|---|---|---|
| P | 0.08250491826111178 | **0.08353209491808701** | 0.0783613920855168 | > 0.08097285816257246 | **PASS** |
| N | 0.009702664586584331 | 0.009391703948852751 | **0.008752316503966327** | < 0.008752316503966327 | FAIL |
| C | 0.1543498596819457 | **0.15093342010005284** | 0.1511367795989751 | < 0.1511367795989751 | FAIL |

SID sha256 `0ccefdbf06d36f349bd0953d17673cd602b98b60e274ecdc4658ec619604343e`; the record is
`results/research/issue288/results/R04.json`; the calibration verified the L1+L2 routing
(0.137/0.136; L3 = 0; the encoder 0).  The in-bucket purity 0.34844, the collision-weighted bucket
size 225.7.

**The level axis is exhausted and non-monotone**: the L1 codeword (the best P and the best C), the L2
prefix (the worst N/C), the final q (the best N at the ceiling, the weakest P).  **No level gives the
L1's C together with the final-q's N**, which is what the acceptance point needs.  H77 REFUTED.

**The four measured axes now** (P, N, C of every #288 export): the pair construction (R01: 0.0819 /
0.00982 / 0.1621), the force (R02 10 %: 0.0844 / 0.01009 / 0.1580; R03 end-ramp: 0.0824 / 0.00979 /
0.1593), the level (R04: 0.0825 / 0.00970 / 0.1544).  The #287 R1 form (the L1, the strict index, the
2 % budget) remains the frontier point: P 0.083532 (pass), C 0.150933 (pass), N 0.009392 (fail by
0.00064).

## R05 — pre-registered: the pattern-stratified sampler (the sampling axis)

The frozen #274 index has 6 direction patterns with the counts 516-9,683 (an 18.8x range); the
uniform sampler spends 36 % of each step's 256 groups on one structural role and 1.9 % on another.
R05 splits every step's groups equally across the observed patterns (the rare roles get equal
coverage), everything else = the #287 R1 form.  Four deterministic sampler tests assert the coverage,
the determinism, the fallback and the hold-out isolation.

Falsifiable prediction: P > 0.080973, N < 0.008752, C < 0.151137, and the in-bucket purity above the
0.3542 measured maximum.
