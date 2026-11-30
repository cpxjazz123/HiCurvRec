# Issue #347 — mechanism contract (frozen before implementation)

## The graphs (2018 training interactions only)

- The original graph: the directed weighted item graph from the adjacent-event stream (the
  consecutive `history` pairs + `(history[-1], target)`; the duplicate counts as the weights; the
  self-loops removed; the dedup rule = the maximal weight per ordered pair).
- The triangle rule (pre-fixed): a closed directed triangle (a→b→c→a); the orientation taken as
  canonical (the lexicographically smallest rotation); the support = the minimum of the three
  ordered-pair counts; the supernodes = the **top 4,096** triangles by the support (the budget
  fixed before the construction; the rest dropped and counted).
- The augmented graph: the original edges + the supernode incidence (each supernode ↔ its three
  members, bidirectional). The member→supernode→member propagation is guaranteed by one GGNN layer
  over the incidence; the supernodes are propagation-only (no SID).
- The neighbour sampling budget: the per-node incoming/outgoing edges capped at 64 by the weight
  (the fixed rule), the supernode incidence nodes capped at 8.

## The model

- `DualGraphFusion`: the item features (the 768-d T5 vectors) → two independent 2-layer GGNNs
  (the GRU update, the mean/max aggregation with the edge weights): the branch O on the original
  graph, the branch A on the augmented graph. `h = concat(h_O, h_A)` → `Linear(2d, d)` → the residual
  `x' = x + proj(h)`; the RQ-VAE's encoder/rq/decoder unchanged; the RQ-VAE receives `x'`.
- The native behaviour positives/negatives, the contrast loss, the codebook updates, the SID export
  (`_extend_collisions`) and the Sinkhorn assignment cost unchanged; no #346 triangle-completion loss.
- The fusion module is part of the DDP-wrapped model (the model/ package untouched); the head/trace
  helpers see the RQ-VAE through the wrapper's properties.
- The read-only intervention: the same checkpoint with the supernode incidence zeroed → the affected
  items' fused inputs and SIDs compared.

## Tests

The hand-computed 3-node triangle (the supernode incidence; one item→supernode→item message changes
the member's aggregate); the direction (the reverse edges do not create the same aggregate); the
shapes; the two branches' gradients (both GGNNs and the projection receive gradients; the RQ-VAE
path unchanged); the zero-supernode identity (the augmented branch = the original branch when the
incidence is empty); the mutations (>= 5: the residual dropped, the branches swapped/summed, the
incidence direction flipped, the support threshold ignored, the projection dimension wrong).
