# Issue #290 — VERDICT (in progress; the phase-1 ladder and the phase-2 first points measured)

## What is established (with evidence)

| item | evidence | status |
|---|---|---|
| C1 the real r48k2 restored and identified (the R2 upload ≡ the git tree; SID `15011afdc…`; ckpt `a05b9223…`; recall@10 0.06476435871098034; #276 entry 115) | `IDENTITY_290.json` | PASS |
| the §2 curvature study (pre-registered; temporal isolation; the matched cells; no leakage) | `CURVATURE_STUDY.json`: AUC 0.6921, 95 % CI [0.6766, 0.7049], both directed patterns HIGHER | PASS |
| the original mechanism verified on real data (the in-batch contrastive; encoder-only behaviour gradient 0.5061; codebooks None; the one-step encoder delta 0.5509 vs 0.5024) | `VERIFY_ORIGINAL.json` | PASS |
| the §6.1A floor block and the owner's option A (the `euclid_legacy` family; the regression test; the measured floor export effect) | `INFRA_FAULTS.md`, `FLOORED_REFERENCE.json`, `test_floor_install_on_legacy_r48k2.py` | RESOLVED |
| the single-card transcription: neither variant reproduces the frozen L1 (124 large buckets + 132 singletons); the retranscriptions end evenly over 256 codes and the frozen P 0.1329410 is out of reach (~0.09 ceiling); the `0 %` control is banned by the issue's C5 | the R01/R01' diagnostics; the RUN_LOG | RECORDED (open for the owner) |
| the phase-1 ladder (the 10/25/50/75/100 % positive replacement, the corrected transcription) | the table below | MEASURED |
| the phase-2 mask (the predicted false negatives removed from the softmax) | the R06/R07 rows | MEASURED |

## The measured ladder (one checkpoint-bound SID each, the #277 evaluator, 57 439 rows)

| round | mechanism | P | N | C | threshold |
|---|---|---|---|---|---|
| frozen r48k2 | — | 0.13294103309598007 | 0.008601498927791409 | 0.0712978403221215 | the target |
| R01 | 10 %, the 16 384-row Sinkhorn transcription (recorded as transcription-invalid) | 0.092463309 | 0.004296659 | 0.054459674 | N, C pass |
| R01' | 10 %, the four-rank accumulated gradient | 0.087988997 | 0.004239762 | 0.052548095 | N, C pass |
| R02 | 25 % | 0.085865005 | 0.004192907 | 0.048765608 | N, C pass |
| R03 | 50 % | 0.085464580 | 0.004162449 | 0.046650669 | N, C pass |
| R04 | 75 % | 0.082957572 | 0.004139092 | 0.038597633 | N, C pass |
| R05 | 100 % (the phase-1 base) | 0.076898971 | 0.004126689 | 0.033513645 | N, C pass |
| R06 | phase 2, the mask 10 % on R05 | 0.070509584 | 0.003892535 | 0.039858462 | P↓ C↑ vs R05 |

## The established knowledge

1. **The sectional curvature carries a real, pre-registered signal** for the behaviour association
   (AUC 0.692 with the temporal isolation and the exact matching), but the observed transition is
   the strongest positive: replacing it with a curvature-selected partner moves the L1 partition's
   P monotonically **down** (0.0880 → 0.0769 along 10→100 %) while the L3 collision falls
   monotonically (0.0525 → 0.0335). The positive replacement is a C mechanism with a P cost.
2. **The phase-2 candidate mask** (the false-negative protection) is the wrong direction in this
   loss: removing the source's most similar candidates weakens the contrast that keeps the L3 codes
   distinct (C +0.0063 at the 10 % mask) and P falls further.
3. The N and C acceptance thresholds are cleared by **every** round from R01 onward (the transcription
   alone moves them far below), so the issue's remaining failure axis is P — and P is dominated by the
   hardware transcription (the frozen 4-rank data order), not by the sampling under test.
