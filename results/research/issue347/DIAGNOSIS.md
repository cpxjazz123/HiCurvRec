# Issue #347 — DIAGNOSIS

## Phenomena (the #338–#345 lineage)

- #338/#339: the closed-triangle local topology correlates with the dcb's hits; the L1 sharing is not
  the carrier. #342: the pre-quant geometry auxiliary did not separate. #343/#344: the loss-side and
  soft-target variants were below the baseline. #345: the direct role supervision on the L1+L2 prefix
  improved the chain/common-role readability (+3–4 AUPRC over the degree reference) but the L1
  retention was unchanged (0.1480 = the baseline's).
- The common thread: supervision targeted at the loss or the head does not move the *input*
  representation's structure; the quantiser sees the same item vectors.

## Competing explanations

| id | explanation | evidence | status |
|---|---|---|---|
| H1 | The item vectors entering the RQ-VAE carry no explicit triangle context; aggregating the triangle supernodes into the pre-quantisation representation can add the structure the SID hierarchy then preserves. | #345: the quantised prefix could predict the chain roles but not change the SID sharing; the input side was never changed. | UNTESTED |
| H2 | The extra GGNN capacity/parameters, not the supernode messages, could move the SID (any representation change helps or hurts). | #344: representation-side targets collapsed the codebook; the read-only supernode-off intervention + the frequency/degree-matched comparison target this. | UNTESTED |
| H3 | The pipeline variance bounds the effect (<0.006). | #342–#344's cross-regime differences. | SUPPORTED (partial) |

## Six pre-dispatch questions

1. **Problem**: whether explicitly aggregating the triangle context before the residual quantiser
   makes the SID more decodable and improves the final recommendation over the frozen baseline.
2. **Evidence**: the prior supervision variants never changed the quantiser's input; #345's role
   readability without SID sharing suggests the input, not the head, is the lever.
3. **Mechanism**: two GGNNs (the original behaviour graph / the augmented graph with the triangle
   supernodes) produce a residual added to the item vector; the quantiser then sees a
   triangle-aware representation; the native loss/export/Sinkhorn are untouched.
4. **Substantive difference**: the first mechanism that changes the **quantiser input** with an
   explicit graph-structural message path (item→supernode→item), rather than adding a loss or head.
5. **Judgement metrics**: the vs-baseline per-user paired test R@10 (the CI lower bound > 0); the
   Stage2 structure diagnostics; the read-only supernode-off intervention.
6. **Knowledge if it fails**: whether the triangle context at the quantiser input is a lever for the
   SID/recall, or the extra graph capacity is neutral/harmful at this protocol.

## Constraints

- One candidate, one seed, 2018 only; the baseline reused; the comparison is for the whole dual-graph
  encoding (no attribution to the supernodes/extra params/curvature).
