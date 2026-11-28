## #288 R02 result — the 10 % budget coarsens: the budget is not the lever (1 of 3)

R02 (`stage2_RQ-VAE/TIGER_l1_budget10_rq`; the #287 R1 form — the #274 index, the L1 selected
codeword, the frozen margin 0.2529585361480713 — with the pair gradient budget raised 2 % → 10 %)
judged on its own checkpoint-bound export with the frozen #277 evaluator:

| metric | R02 | the 2 % form (#287 R1) | TIGER (0 %) | threshold | verdict |
|---|---|---|---|---|---|
| P | **0.08436776406274482** | 0.08353209491808701 | 0.09253294799700552 | > 0.08097285816257246 | **PASS** |
| N | 0.01008638602930207 | 0.009391703948852751 | 0.011456922353416539 | < 0.008752316503966327 | FAIL |
| C | 0.1579696587627608 | **0.15093342010005284** | 0.16927644690283483 | < 0.1511367795989751 | FAIL |

SID sha256 `5f4b8d7c672444416dca2424ea5842e282f981d4fe259cbcde3d51e60024b781`; the record is
`results/research/issue288/results/R02.json`; the calibration verified the change (λ 2.112e-06 →
5.875e-06, the pair gradient reaching the L1 codebook only, the encoder 0).

**Why it failed, and what it teaches**: the 5x stronger pair term **coarsened** the partition
(N 0.009392 → 0.010086, C 0.150933 → 0.157970) and the in-bucket purity fell (0.3534 → 0.3503).
Together with the TIGER (0 % budget, C 0.169276) and the 2 % form (C 0.150933), the C-vs-budget curve
is **non-monotone with its optimum near 2 %** — the pair term's force is not the missing lever; more
force buys coarsening, not behavioural purity. H75 REFUTED.

**The L2/L3 decomposition** (`DIAGNOSIS.md`, `L23_DATA.json`): the in-bucket (L2,L3) refinement is
~0.916–0.922 across every mechanism (the large buckets refine only 0.77–0.82), so **C is driven by the
L1 bucket-size inequality** (the collision-weighted size Σn_k²/N: TIGER 266.5 → C 0.169; R01 231.9 →
0.162; R3 225.2 → 0.154; #287 R1 223.7 → 0.151; R2 218.5 → 0.151 with the best refinement) — the
same driver as N. The plain bucket mean is 96 in every export (the Sinkhorn balance holds).

## R03 — pre-registered: the end-phase schedule (2 % → 10 % over the last 20 % of the steps)

The measured fact that motivates it: every #287/#288 run's **mid-training** collision (0.129–0.142)
was better than its **final-epoch export** (0.15–0.16) — the end-phase optimisation drifts the
partition coarser and the frozen protocol exports exactly that state.  R02 showed a *flat* 10 %
coarsens from the start; R03 confines the same strength to the end phase (the frozen rule:
`pair_scale = min(1, step/200) · (1 + 4·max(0, (step − 0.8T)/(0.2T)))`, T = 18,000 steps), so the
early partition forms undisturbed and only the final drift is counteracted.

Falsifiable prediction: N < 0.008752 with P > 0.080973 and C < 0.151137; the end-phase collision
must fall below the 2 % form's final 0.150933 while P holds.  If the end ramp coarsens like R02, the
drift is not schedule-addressable and R04 changes the margin selectivity.
