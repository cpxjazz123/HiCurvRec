# Issue #523 diagnosis — two valid defects in the #522 run

## Evidence (read from the formal #522 source snapshot `97125cfd...`)
- `train_rqvae.py:505-508, 641-645, 650-653` call `RC.hier_graph_loss(...)` without
  `cold_curvature`; `ricci.py:248` defaulted it to `True`, so the head always took
  `F.linear(z12+q3)`. The graph-side loss therefore never used `c12`/`c3`.
- `train_rqvae.py:519-527` all-reduced only `head.parameters()` and clipped
  `model+head`; `field.parameters()` were outside `DDP(model)` and outside both lists.
  The four ranks started from a broadcast field but updated it with local gradients from
  epoch 501 onward.

## Competing hypotheses
H1: with the readout curvature activated and the field gradient synchronised, the
hierarchical mechanism gains over `graphm3` (prediction: > 2,468 hits; L3 survivors
> 3,236).
H2: the previous negative result is unchanged once the implementation is correct
(prediction: <= 2,468 hits, but `field_max_rank_diff == 0.0`, non-Euclidean audit loss
and non-zero readout curvature are observed).
H3: the field divergence alone caused the loss; the head flag does not matter
(prediction: fixing only the sync recovers the result; refuted because #522's head was
Euclidean by construction).

## Six questions
1. Root cause: the readout curvature was dead and the field gradient was per-rank.
2. Why now: #522's own comment flagged the risk; the formal source snapshot confirms both.
3. Mechanism: mandatory `cold_curvature`, explicit `False` at warm sites, joint
   all-reduce/clip over head+field, embedded field state, recorded rank agreement.
4. Prediction: with correct implementation, either a clear gain (H1) or a clean negative
   (H2) with `field_max_rank_diff == 0.0` and active curvature on both ends.
5. Refutation: if the audit shows `field` divergence, or the readout still linear, the fix
   failed.
6. Knowledge: separates "mechanism ineffective" from "implementation defective".
