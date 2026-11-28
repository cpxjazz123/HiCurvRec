# Issue #290 — VERDICT

## The contract and the round count

The issue's acceptance (C12): one checkpoint-bound SID that **strictly** beats the frozen r48k2 on the
#277 evaluator (57 439 rows): P > 0.13294103309598007, N < 0.008601498927791409,
C < 0.0712978403221215. The round requirement (C7/C11): at least 10 new valid 3000-epoch formal
trainings of this issue. Ten complete formal trainings exist (the R01, R01', R02, R03, R04, R05,
R06, R07, R08, R09), each with its own checkpoint-bound SID and evaluation.

## What is established

| item | evidence | status |
|---|---|---|
| C1 the real r48k2 restored and identified (R2 upload ≡ git `c268db1f3^`; `train_rqvae.py` d703b0c6…; SID `15011afdc…`; ckpt `a05b9223…`; recall@10 0.06476435871098034; #276 entry 115) | `IDENTITY_290.json` | PASS |
| C2 the original mechanism verified: the in-batch contrastive; **the behaviour gradient reaches the encoder only** (0.5061; the codebooks None); one-step encoder delta 0.5509 (w=0.20) vs 0.5024; the loss/geometry/schedule/codebooks unchanged (the restored tree = the R2 upload, byte-identical) | `VERIFY_ORIGINAL.json` | PASS |
| C8 the pre-registered curvature study (temporal isolation: the early-half graph's curvature vs the late-half persistence; matched on degree bucket × CN bucket × directed pattern; no leakage) | `CURVATURE_STUDY.json`: **AUC 0.6921, 95 % CI [0.6766, 0.7049]**, both patterns HIGHER | PASS |
| the §6.1A floor block and the owner's option A (`euclid_legacy` family; the regression test; the measured floor export effect: P −0.00054/N −0.000069/C −0.00069, 239 items moved) | `INFRA_FAULTS.md`, `FLOORED_REFERENCE.json`, `tools/research/stage2/tests/test_floor_install_on_legacy_r48k2.py` | RESOLVED |
| C9 the phase-1 ladder (10/25/50/75/100 % positive replacement; the requested/actual ratios, the fallback, the coverage, the dedup; the digest-keyed cache) | `SAMPLING_MANIFEST.json`, the RUN_LOG | PASS |
| C10 the phase-2 ladder (the curvature candidate mask 10/25/50/100 %) | the RUN_LOG | PASS |
| C14 the ratio-0 stream bit-identical; the mask/legality contract tests; the floor's fresh-interpreter probe; the encoder-update evidence | `stage2_RQ-VAE/TIGER_r48c10a_rq/tests/`, the floor test, `VERIFY_ORIGINAL.json` | PASS |
| the single-card transcription: neither variant reproduces the frozen L1 partition (124 large + 132 singletons); the retranscriptions end evenly over 256 codes (P ceiling ≈ 0.09); the `0 %` control is banned by the issue's C5 | the R01/R01' diagnostics in `EVAL_290.json` | RECORDED |
| C12 the acceptance | the table below | **NOT MET** |

## The measured table (the #277 evaluator; the thresholds from the issue)

| round | mechanism | P | N | C |
|---|---|---|---|---|
| frozen r48k2 | — | 0.13294103309598007 | 0.008601498927791409 | 0.0712978403221215 |
| R01 | 10 %, the 16 384-row Sinkhorn transcription (recorded as transcription-invalid) | 0.092463309 | 0.004296659 | 0.054459674 |
| R01' | 10 %, the four-rank accumulated gradient | 0.087988997 | 0.004239762 | 0.052548095 |
| R02 | 25 % | 0.085865005 | 0.004192907 | 0.048765608 |
| R03 | 50 % | 0.085464580 | 0.004162449 | 0.046650669 |
| R04 | 75 % | 0.082957572 | 0.004139092 | 0.038597633 |
| R05 | 100 % (the phase-1 base) | 0.076898971 | 0.004126689 | 0.033513645 |
| R06 | the mask 10 % on R05 | 0.070509584 | 0.003892535 | 0.039858462 |
| R07 | the mask 25 % | 0.067341005 | 0.003881795 | 0.039939806 |
| R08 | the mask 50 % | 0.065983043 | 0.003954835 | 0.036442022 |
| R09 | the mask 100 % | 0.046135901 | 0.004573048 | 0.042217432 |

Every round from the R01 onward clears the N and C thresholds by a wide margin (N 0.00388–0.00430 vs
0.00860; C 0.0335–0.0545 vs 0.0713). **P never comes close** (the best 0.0879899 vs 0.1329410).

## The established knowledge (the issue's knowledge increment)

1. **The sectional curvature's predictive signal is real and pre-registered** (AUC 0.692 with a wide
   CI over a temporally isolated, exactly matched comparison), but the observed transition is the
   strongest possible positive: replacing it with a curvature-selected partner lowers the evaluation's
   P monotonically (0.0880 → 0.0769 along 10 → 100 %) while the L3 collision falls monotonically
   (0.0525 → 0.0335). **The positive replacement is a C mechanism with a P cost** — the premise that a
   curvature-guided positive raises P is refuted.
2. **The phase-2 candidate mask is the wrong direction in this loss**: removing each source's most
   similar candidates (the predicted false negatives) lowers P (0.0769 → 0.0705 → 0.0673 → 0.0660 →
   0.0461) while C stays above the unmasked base's 0.0335 (0.0399, 0.0399, 0.0364, 0.0422) and N rises
   at the full mask (0.004573): the masked candidates are the contrast's strongest separators, and at
   100 % the mask removes the entire candidate set's discriminative mass.
3. **The P axis is dominated by the hardware transcription, not by the sampling under test.** The
   frozen r48k2's L1 partition (124 large behavioural buckets + 132 far singletons, P 0.1329) is an
   artifact of its four-rank data order; both faithfully accumulated single-card retranscriptions end
   evenly spread over 256 codes with a P ceiling ≈ 0.09. The issue's C5 bans the `0 %` control that
   would quantify this, so the absolute acceptance cannot be adjudicated on this host; the
   within-lineage comparisons (the ladder) remain valid and are the measured contribution.

## The open items and the recommendations

* C12 not met; C11 requires the issue to stay **OPEN** and continue evidence-driven iteration.
* The next legal step within the issue's scope: the owner's decision on the transcription confound —
  (a) authorize the `0 %` retrain as the matched control (relaxing C5), or (b) provide the four-card
  host to reproduce the frozen trajectory; without either, no sampling change can be adjudicated
  against the frozen P.
* C13's paired anchor confidence intervals and the frozen predictor diagnostic are `NOT_RUN`: the
  evaluator emits the point metrics only, and the P failure makes the Recall-side diagnostic moot;
  the per-level occupancy, prefix entropy, L2/L3 refinement and behavioural-purity metrics are in
  `EVAL_290.json`.
