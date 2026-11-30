# Issue #344 — VERDICT

Single-candidate mechanism experiment: the frozen beh_rq binary behavior contrast replaced by a
directed soft next-item distribution CE. 2018, seed 42, Stage2 1000 epochs, frozen Stage3.
INFRA_MODE `FROZEN`. The Stage2 ran on the four-card host; the Stage3 on the single card (the
documented §19d0b deviation; the layout caveat recorded).

## C1 — the soft transition target

The frozen counts (787,719 directed adjacent pairs, 107,900 distinct, 9,868 anchors; the train sha
`813b24be…`) and the batch-shared candidate set (the batch's unique successors ∪ the top-512
in-degree denominators; ≈1,648 items) with `q = (c + 0.01)/Z` over C. The recorded batch statistics:
the retained target mass **0.695**, the coverage (all successors in C) **0.026**, the smoothing
share 1.6e-5 — the truncation is substantial and the q rows are renormalised accordingly (the
issue's recording requirement; no threshold was specified).

## C2 — the student side and the gradient paths

The existing differentiable proxy (`_residuals_with_trace`) with independent source/target
projections (the asymmetry verified: the same pair scores differently in the two directions); the
training-only head sits outside the DDP wrapper (the manual gradient average) and is not exported.
The reported actual paths: the encoder and the head receive gradients; the STE proxy carries **no**
gradient into the codebook embedding parameters; the native quantisation loss does (verified in the
unit test — the documented routing, not a silent switch to the pre-quantisation representation).

## C3 — the pre-training gate

11/11 tests: the q sum = 1, the counts direction, the head asymmetry, the soft-target directional
intervention, the reported gradient paths, the zero-weight native schedule, and 6 mutations each
caught by the named assertion (`MUTATIONS_344.md`). The real-entry smoke passed (entry collision
0.0387, the behaviour graph N/A).

## C4 — the baseline

The frozen beh_rq/dcb (R2 123, SID `a4aae887…`, generation `19-23-18`, R@10 0.103585) reused; its
checkpoint/SID/predictions/trace untouched; no baseline retraining. The candidate's Stage3 ran on
the single-card layout (the training batch 4096/process vs the baseline's four-card 16,384; the
inference batch 512) — recorded as the comparability caveat the issue allows.

## C5 — post-training

The checkpoint/SID hashes bound; the SID collision **0.232816** (admissible at the <0.40 gate but
far above the baseline's 0.0432); the effective rank 4.96; the quantisation error 0.0696. The #277
same-SID retention: P_L1 **0.4076** vs the baseline's 0.1480, N_L1L2 0.0570 vs 0.0532, C_full 0.
The held-out event-level probe (the same soft-target bilinear head fitted on the train pairs for
both representations, the 20,000 held-out pairs, 1,682 evaluable):

| arm | pre-quant MRR / Top10 / NLL | quantized MRR / Top10 / NLL |
|---|---|---|
| baseline_beh | 0.1038 / 0.1938 / 6.258 | 0.1027 / 0.1938 / 6.262 |
| tedsoft | 0.0881 / 0.1599 / 6.273 | 0.0848 / 0.1677 / 6.281 |

The event-level transition ranking is **worse** than the baseline's on both representations.

## C6 — the primary metric

The Stage3 R@10 = **0.080979** vs the frozen baseline 0.103585; the user-paired Δ = **−0.022606**
[**−0.025513, −0.019417**]; net −560 hits (484 candidate-only / 1,044 baseline-only). The
pre-registered lower-bound>0 rule **fails**; the candidate is far below the baseline.

## C7 — the stepwise reconciliation and the conclusion

| stage | tedsoft | baseline |
|---|---|---|
| true L1 in beam | **0.9999** | 0.5109 |
| conditional L2 given the L1 | 0.3039 | 0.1737 |
| **L2 on the common sample (12,655 rows)** | **0.4447** | 0.3399 |
| full SID in final | 0.0960 | 0.1247 |
| item Top-10 | 0.0810 | 0.1036 |
| first drop step1 / step2 / step3 | 2 / 17,241 / 4,740 | 12,117 / 8,353 / 995 |

- **Implementation**: the soft-target replacement is real and verified; the head/counts/candidates
  are training-only.
- **Activation**: the soft CE ran every epoch from 501 (≈6.95); the retained mass/coverage recorded.
- **Transition retention**: the soft targets **improved the conditional ranking** — given the true
  L1, the candidate's L2 survival 0.4447 vs 0.3399 (+10.5 pp) — but the coarse code collapsed
  (L1 in beam 0.9999, collision 0.2328): the first-level codebook lost its discriminative use and
  the beam's triage moved almost entirely to the second level, where 17,241 rows are pruned.
- **Recommendation**: the soft next-item distribution is learnable and carries useful ordering
  signal, but the whole replacement as designed ends **far below** the frozen baseline
  (Δ −2.26 pp, CI [−2.55, −1.94]). The bottleneck exposed is the **coarse-code capacity/usage**
  under this supervision, not the soft targets' informativeness. The attribution among the soft
  labels, the directional head and the routing is not separable (the issue states this).

## Closing checks (§6.4)

1. Production code implemented: the candidate tree (the soft module + the trainer integration) and
   the tests; the smoke + the full run. **Yes**
2. Tests executed: 11/11 mechanism/mutation tests; the smoke passed. **Yes**
3. Training completed: the Stage2 1000-epoch run + the Stage3 frozen-protocol run (single card). **Yes**
4. Infra boundary: FROZEN (the candidate tree + `results/research/issue344/` + the #343 archival);
   no public framework/Stage3-entry/baseline/assets changes. **Yes**
5. Remaining executable tasks: none within the issue scope. **No**
