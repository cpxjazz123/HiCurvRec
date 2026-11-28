## #288 — paused on the owner's instruction ("结束正在运行的任务")

The running R05 training (`TIGER_l1_strata_rq`, dispatch `stage2_940d7c8e19e847df842185b9cab266e3`)
was terminated through `stage2_stop` (the pids 1739772/1739782/1739809, ~epoch 600-800 of 3000) and
the attached export/evaluation chain was cancelled.  No GPU or worker process remains.  Per the issue's
own rule ("失败启动、调试、重复试验…不计轮数") the interrupted R05 **does not count**: the issue stands at
**4 completed rounds (R01–R04)**.

### The state at the stop (everything committed and pushed, `064fa664`)

| round | the single main change | P | N | C | thresholds |
|---|---|---|---|---|---|
| R01 | the pair construction: the same-anchor pairs on the final hard q | 0.081948 | 0.009817 | 0.162078 | P |
| R02 | the gradient budget 2 % → 10 % | 0.084368 | 0.010086 | 0.157970 | P |
| R03 | the end-phase schedule 2 % → 10 % over the last 20 % | 0.082418 | 0.009789 | 0.159312 | P |
| R04 | the supervision position: the L2 prefix q = c1 + c2 | 0.082505 | 0.009703 | 0.154350 | P |
| ref | the #287 R1 form (the frontier point) | **0.083532** | 0.009392 | **0.150933** | P, C |
| ref | R2 (#274) | 0.078361 | **0.008752** | 0.151137 | — |
| gate | — | > 0.08097285816257246 | < 0.008752316503966327 | < 0.1511367795989751 | |

The measured knowledge (all with reproducible evidence under `results/research/issue288/`):

1. **The force axis is exhausted and non-monotone**: 0 % (TIGER) → N 0.011457 / C 0.169276; **2 %** →
   0.009392 / 0.150933 (the optimum); 10 % flat (R02) → 0.010086 / 0.157970; 2 %→10 % end-phase (R03)
   → 0.009789 / 0.159312.  More force coarsens; the 2 % strict form is the optimum.
2. **The level axis is exhausted and non-monotone**: the L1 codeword (the best P and C), the L2 prefix
   (the worst N/C), the final q (the best N at the ceiling, the weakest P).  No level gives the L1's C
   with the final-q's N.
3. **C is driven by the L1 bucket-size inequality**, not the L2/L3 shaping: the in-bucket (L2,L3)
   refinement is 0.916–0.922 across all five mechanisms (the large buckets 0.77–0.82).
4. **The in-bucket behavioural purity is 0.333–0.354** in every export — the measured ceiling on P;
   the pair terms barely move it (+2 pp over five mechanisms).
5. **The curvature's within-stratum information is weaker than the degree sum** (the pooled AUC over
   2.84 M pairs: 0.7291 vs 0.8707) — the curvature screen is a scale proxy.

### The frontier and the gap

The best candidate is still the #287 R1 form: **P 0.083532 (pass), C 0.150933 (pass), N 0.009392
(fail by 0.00064 = 7.3 %)**.  The acceptance point (P > 0.080973, N < 0.008752, C < 0.151137) is
outside the measured frontier of the four axes explored here.

### Resume plan (recorded in `PROGRESS.json`)

- R05 (built, 28 tests green, the smoke passed): the **pattern-stratified sampler** — the #274 index
  has 6 direction patterns, the counts 516–9,683 (18.8×); the uniform sampler spends 36 % of each
  step on one role and 1.9 % on another.  Restart with `stage2_start` on
  `stage2_RQ-VAE/TIGER_l1_strata_rq`.
- R06+: the two-pair ranking (the #274 pair + the anchor-centred pair in one loss), the second-order
  curvature selection, and the combinations — all within the frozen boundary.
