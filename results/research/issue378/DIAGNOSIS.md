# Issue #378 diagnosis — why the next candidate stops rewarding code sharing

## 1. Observed phenomena (not yet root causes)

The issue records the following observations. They are treated as ground truth; the numbers below are
recomputed from the cited local SID files where the file exists.

| run | SID path | L1 / L2 / L3 unique | max L1 bucket | triple collision |
|---|---|---:|---:|---:|
| R2 123 `beh_rq` | `results/stage2_RQ-VAE/_runs/stage2_dcb688995daf439fa1d4dbf6e7784253/TIGER_2018_beh_rq/result/item_sids.json` | 172 / 250 / 256 | 283 | 0.0464 |
| R2 159 `hop2diff_rq` | `results/stage2_RQ-VAE/_runs/stage2_622dd46d44774a5999d5aa3a43f2a30e/TIGER_2018_hop2diff_rq/result/item_sids.json` | 23 / 112 / 245 | 3,939 | 0.3873 |
| #376 `finehop_rq` | `results/stage2_RQ-VAE/_runs/stage2_b5142f27589242988f583ae2c6a1bffb/TIGER_2018_finehop_rq/result/item_sids.json` | 16 / 69 / 87 | 3,049 | 0.8474 |

The #376 SID fails the frozen Stage3 gate (`collision = 0.8474 >= 0.4`), so it has no Stage3 result.
The valid Stage3 comparison is R2 123 (`test_R@10 = 0.10358`,
`results/stage3_T5Train/TIGER_2018_beh_rq/logs/Amazon_2018_Instruments/Nov-29-2026_19-23-18/test_final.json`)
against R2 159 (`test_R@10 = 0.07953`,
`results/stage3_T5Train/TIGER_2018_hop2diff_rq/logs/Amazon_2018_Instruments/Dec-01-2026_14-02-05/test_final.json`).

The issue additionally reports, for the R2 159 test, first-dropout L1/L2/L3 = 4 / 13,789 / 7,856 and only
28.44% of rows retaining the correct L3 after the correct L2. Those are the issue author's measurements; the
local DDP4 prediction shards cannot reproduce that exact statistic, so this diagnosis does not treat the
exact counts as independently re-derived. The direction is consistent with the structural counts: when L1
has only 23 codes, coarse retrieval is easy, while fine prefixes compete for the remaining distinctions.

## 2. Candidate root causes (competing explanations)

### H378-A (primary): supervision that rewards co-assignment concentrates the codebook

The baseline behaviour term and the #376 diffusion-KL term both reward neighbouring items being close in
code space (contrastive pairs / shared-parent soft code distributions). A codebook concentrated on a few
codes makes the coarse prefix cheap, but it removes the fine distinctions the beam needs at L2/L3.
The observed ordering (beh 172 L1 codes -> R2 159 23 -> #376 16) is consistent with this, but the three runs
also differ in target and weight, so the causal direction is **INCONCLUSIVE**, not established.

### H378-B (alternative): concentration is an optimization/schedule artefact

Sinkhorn at L3 plus an auxiliary weight up to 0.20 can collapse usage even if the target does not explicitly
reward sharing. If this were the main cause, a fixed target at weight <= 0.02 would preserve occupancy
regardless of target identity. Discriminating observation: occupancy of the new candidate; if it still
collapses at 0.02, H378-B gains.

### H378-C (alternative): the bottleneck is fine-prefix beam competition

The R2 159 issue report (L1 almost free, L2/L3 dominate the first loss) suggests the Stage3 beam/scoring
path is the limiting factor. A stronger Stage2 target might not move R@10 even if it changes codebook usage.
Discriminating observation: Stage3 R@10 of the new candidate versus occupancy.

### H378-D (null): Stage3 model/beam capacity is the bottleneck

No Stage2 target change can improve full recall because the frozen T5/beam cannot exploit finer SIDs.
This is the explicit null; it is retained so a positive occupancy result is not mistaken for a recall gain.

## 3. Mechanism targeting

| root cause | mechanism path | expected intermediate change | falsifier |
|---|---|---|---|
| H378-A | fixed per-item graph coordinates; no negative pairs and no learned neighbour co-assignment | occupancy preserved/increased; max bucket falls | occupancy still collapses at weight 0.02 |
| H378-B | same, with the auxiliary weight capped at 0.02 and the frozen ramp | loss term is small relative to recon/quant | occupancy collapses even with a fixed target |
| H378-C/D | measure Stage3 R@10 separately from occupancy | no prediction; report both | R@10 unchanged while occupancy recovers |

The new term reads the **public cumulative hard quantized vector** through a linear readout and regresses a
fixed, item-discriminative target. It has no term in which two items are rewarded for landing on the same
code: each item's own coordinate is the only target.

## 4. Six pre-training questions

1. **What problem is being solved?** The candidate must provide a discriminative item-level Stage2 signal
   without the codebook concentration observed under the behaviour and diffusion co-assignment objectives,
   and then be judged by the frozen Stage3 protocol.
2. **What evidence says this is the failure?** The three SID occupancy profiles above and the #376 collision
   gate; the issue's first-dropout report. The causal link remains INCONCLUSIVE, which is why the new run
   separates occupancy from recall.
3. **Why should the new mechanism act on it?** A fixed graph-coordinate target has no pairwise or
   neighbour-sharing reward; the only way for the head to reduce the loss is to make each item's hard
   quantized vector predict that item's own coordinates. The 0.02 cap bounds interference with the public
   reconstruction/quantization objective.
4. **What is materially different from previous attempts?** No behaviour-contrastive pairs, no diffusion-KL
   over neighbours, no learned soft co-assignment. Fixed target; linear head; hard quantized input with the
   existing STE; head discarded from the SID export.
5. **Which metrics decide?** Coverage, per-level unique codes and maximum bucket, triple collision, the
   gradient/hard-output acceptance checks, and Stage3 `test_R@10` under the frozen protocol.
6. **If it fails, what new knowledge is obtained?** If occupancy is preserved but R@10 does not improve,
   H378-C/H378-D gain and the next round must attack the fine-prefix/beam path rather than Stage2 occupancy.
   If occupancy still collapses, H378-B gains and the next round must separate schedule/weight from target.

## 5. Low-cost evidence before dispatch

- Target construction is deterministic and hash-bound; no Stage2 retraining was used to diagnose.
- The hard-quantized readout and gradient route are tested with the real model and the real target (see
  `MODULE_CHECKS.json`), so the run is not launched on an untested STE path.
- The previous SID profiles were recomputed from their exported JSON; no new training was required for the
  diagnosis.

## 6. Still uncertain

- Whether the reported first-dropout profile is a property of the checkpoint or of the beam layout. The
  local DDP4 shards do not expose the exact per-row counter used in the issue; this is marked INCONCLUSIVE.
- Whether preserving occupancy alone changes R@10. The run is designed to answer that, not to assume it.
