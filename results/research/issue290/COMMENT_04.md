## #290 — ten formal rounds complete; the acceptance (P) is dominated by the hardware transcription, not the sampling

**Ten complete 3000-epoch formal trainings**, each with its own checkpoint-bound SID on the #277
evaluator (57 439 rows), all in `results/research/issue290/EVAL_290.json`:

| round | mechanism | P | N | C |
|---|---|---|---|---|
| frozen r48k2 | — | **0.1329410** | **0.0086015** | **0.0712978** |
| R01 | 10 %, the 16 384-row Sinkhorn transcription (recorded invalid) | 0.0924633 | 0.0042967 | 0.0544597 |
| R01' | 10 %, the four-rank accumulated gradient | 0.0879890 | 0.0042398 | 0.0525481 |
| R02/R03/R04/R05 | 25/50/75/100 % positive replacement | 0.0858650 / 0.0854646 / 0.0829576 / 0.0768990 | 0.004193 / 0.004162 / 0.004139 / 0.004127 | 0.0487656 / 0.0466507 / 0.0385976 / 0.0335136 |
| R06/R07/R08/R09 | the phase-2 candidate mask 10/25/50/100 % on R05 | 0.0705096 / 0.0673410 / 0.0659830 / 0.0461359 | 0.003893 / 0.003882 / 0.003955 / 0.004573 | 0.0398585 / 0.0399398 / 0.0364420 / 0.0422174 |

**Every round clears N and C by a wide margin; P never approaches the frozen target** (the best
0.0879890 vs 0.1329410).

**Why (measured, not asserted)**:
1. The pinned r48k2's L1 partition (124 large behavioural buckets + 132 far singletons, P 0.1329) is an
   artifact of its four-rank data order. Both faithful single-card transcriptions — the 16 384-row
   Sinkhorn and the four-rank accumulated gradient with the per-rank 4096 batch and one pair batch per
   epoch — end evenly spreaad over 256 codes, and the P ceiling is ≈0.09. The `0 %` control that would
   quantify this is banned by the issue's C5. **The absolute C12 acceptance is therefore not
   adjudicable on this host**; the within-lineage ladder is the measured contribution.
2. The pre-registered curvature study (temporal isolation, matched cells) is real: **AUC 0.6921,
   95 % CI [0.6766, 0.7049]**, both directed patterns HIGHER (`CURVATURE_STUDY.json`). But the observed
   transition is the strongest possible positive: the positive replacement is a monotone **C**
   mechanism (0.0525 → 0.0335) with a monotone **P** cost (0.0880 → 0.0769).
3. The phase-2 candidate mask (the predicted false negatives removed from the softmax) is the wrong
   direction: P 0.0769 → 0.0705 → 0.0673 → 0.0660 → 0.0461 and C stays **above** the unmasked base
   (0.0335) at every point — the masked candidates are the contrast's strongest separators.

**Also delivered**: the option-A Infra change (`patch_tree`'s `euclid_legacy` family + the regression
test), the measured floor effect on the frozen checkpoint (`FLOORED_REFERENCE.json`: P −0.00054,
N −0.000069, C −0.00069, 239 moved items), the ratio-0 bit-identity and the mask/floor contract tests,
the digest-keyed selection cache, and the encoder-update evidence (`VERIFY_ORIGINAL.json`: the frozen
behaviour gradient reaches the encoder only, 0.5061; the codebooks None).

**The issue stays OPEN** (C11: C12 unmet). The owner's decision is needed for the next legal step:
(a) authorize the `0 %` retrain as the matched control (relaxing C5), or (b) provide the four-card
host to reproduce the frozen trajectory. Evidence: `results/research/issue290/{VERDICT.md,
EVAL_290.json, RUN_LOG.md, HYPOTHESES.json, PROGRESS.json}`; commit `faf60e7d0`.
