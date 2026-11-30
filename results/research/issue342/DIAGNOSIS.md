# Issue #342 — DIAGNOSIS (root cause before the mechanism)

## Phenomena (measured, from the #338–#341 lineage)

- #338: the closed-triangle relation contributes 55 % of the dcb's net new L1 sharing.
- #339: the new sharing does **not** explain the recall advantage (the closed|neither cell shows the
  same or larger per-sample advantage).
- #340: same-L1/different-L2 hard negatives assigned to the triangle positives changed neither
  R@10 (Δ −0.000242 [−0.002422, +0.001938]) nor the closed-triangle conditional L2 (+0.0023,
  CI crossing zero).
- #341: the #340 hard negatives overlap the actual beam competitors at 1.48 %/1.38 %, **below** a
  frequency-matched pool reference (4.52 %/5.33 %) and the ordinary negatives (2.69 %/2.26 %); the
  dominant category is the mining-target sampling mismatch (16,080/15,136 rows), not the pool.

## Candidate root causes (competing explanations)

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | The Stage2 continuous representation does not encode the local graph distance structure (the encoder's latent geometry is not aligned with the behavior graph), so the SID hierarchy loses structure that the beam then cannot recover. | #339: the closed samples' advantage exists without the new sharing; the L1 survival is high but the conditional L2/L3 drop is where the hits vanish. | UNTESTED |
| H2 | The loss-side signal (hard negatives, contrast) is not the lever: the budget was misallocated (#341), so prior negative results say nothing about the geometry of the encoder. | #341 coverage/mismatch; #340 null result. | SUPPORTED |
| H3 | The quadratic midpoint deviation is a property of the Euclidean latent that the RQ-VAE's reconstruction loss leaves free; aligning it to the graph can only act if the layer's targets are actually assigned (the permutation control tests exactly this). | the Δ identity (parallelogram law) holds for the midpoint; the graph target is a different quantity. | UNTESTED |

## The six pre-dispatch questions

1. **Problem**: the Stage2 encoder's pre-quantization geometry is not supervised against the local
   graph distance structure; the SID hierarchy may lose structure the beam cannot recover.
2. **Evidence**: #339/#340/#341 show the loss-side levers (sharing, hard negatives) do not move the
   recall and the negative budget was misallocated; the geometry side was never directly supervised.
3. **Mechanism**: an auxiliary encoder-only Huber loss on the normalized quadratic midpoint deviation
   Δ_d drives the latent's local distance structure toward the frozen training graph's shortest-path
   Δ_graph; if the latent carries the structure, the quantizer's SID hierarchy can preserve it.
4. **Substantive difference from prior failures**: #340 changed the sampling of the contrastive
   negative set; #342 changes the encoder's target function (a direct regression of a graph-derived
   geometric quantity), with a within-layer permuted control that keeps every nuisance factor fixed.
5. **Judgement metric**: the paired test R@10 real vs permuted (user-bootstrap CI lower bound > 0);
   the secondary vs-native; the stepwise reconciliation.
6. **Knowledge if it fails**: whether the encoder geometry is causally upstream of the SID/recall
   (the permutation control separates "any extra regularization" from "the graph targets"); a null
   result would exclude the geometry-alignment path at this stage of the pipeline.

## Known constraints

- The single-GPU/four-GPU launcher: the current host exposes four A100 cards; the launcher's nproc=4
  recipe applies, global batch unchanged.
- The auxiliary gradient imbalance risk (#312/#313): the pre-registered real-time cap + fallback.
- No ablation training beyond the required control pair (single run per arm, seed 42).
