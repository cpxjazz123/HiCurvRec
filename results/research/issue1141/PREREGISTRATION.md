# Issue #1141 pre-registration - curvature-weighted L1 partition

Locked before running the offline partition diagnostic. No Stage2/SID/Stage3/
Stage4/R2 and no training.

## Fixed inputs

- Frozen graph `assets/behavior_graph_2018/forward.npz`; reciprocal graph
  `A=B⊙B^T`; 9,922 items; 2,052 degree>0 nodes; 3,578 edges.
- Phase 1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`
  (L1 column only).
- Phase 1 target `results/research/issue956/graphrecip_k64_base_coords.npz`
  (valid mask only).
- Stage1 embeddings `stage1_GeneEmbedding/output_2018/sentence_t5.npy`.

## Curvature and weights

- `F(e)=4-d_i-d_j+3T(e)` (augmented unit-weight Forman).
- `F_orth(e)=F(e)-mean{F(e') : (min d,max d) identical}`.
- `Fhat=F_orth/mean|F_orth|`; if the scale is zero, `Fhat=0`.
- `z=(Fhat-mean(Fhat))/std(Fhat)`; `w=exp(clip(z,-3,3))`. The clip is a fixed
  numerical bound, not a tuned value; the clipped share is reported.
- `w` is positive; `w=1` exactly when curvature has no variation.

## L1 objective and refinement

- `cost[i,k]=||x_i-c_k||²`; production uses the trained encoder latent and L1
  centers; the offline diagnostic uses PCA-whitened Stage1 embeddings as a
  declared proxy (128 components, `random_state=42`).
- `dist_scale=mean_{active i} cost[i,token_i]`.
- `wdeg_i=sum_{j~i} w_ij`; `eta=dist_scale/mean_{active i} wdeg_i`.
- Objective `J=(1/N)Σ cost[i,a_i] + eta*(1/N)Σ_{cut} w_ij`.
- One deterministic pass over graph edges in lexicographic order. A swap of
  items in different L1 buckets is accepted only if it strictly decreases `J`;
  each item moves at most once. No random restarts, no tuning.

## Zero-flow identities

- `eta=0` -> return Phase 1 L1 tokens bitwise.
- `max(w)-min(w)<=1e-12` (including all `Fhat=0`) -> return Phase 1 tokens
  bitwise.
- L2/L3 tokens are never changed; the SID differs only in column 0.
- `K=256`; codebooks `256/256/256`; `model/layers.py`, `model/model.py`,
  `model/__init__.py` byte-identical to Phase 1; `model/utils.py` only gains
  `random_state=42`.

## Production safety gates

If `reassigned_fraction < 0.03`, `cut_reduction < 0.05`, or
`reassigned_fraction > 0.10`, the production export falls back to the Phase 1
L1 tokens. These are pre-registered acceptance gates, not assignment
parameters.

## Offline diagnostic and controls

- Active items: the 2,052 Phase 1 valid target items; inactive items are frozen.
- Metrics: weighted positive cut reduction, reassigned fraction, per-bucket
  Jaccard, degree and component-size distributions of reassigned items.
- Controls, same `eta`: (a) global weight permutation; (b) weight permutation
  within unordered degree strata. Seeds fixed at 42.
- Support: at least 100 active items and 100 edges.

## Decision rule

- `COVERAGE_INSUFFICIENT` if support is below the minimum.
- `UNSTABLE` if reassigned fraction > 0.10.
- `WORTH_PILOT` only if:
  - `0.03 <= reassigned_fraction <= 0.10`;
  - `cut_reduction >= 0.05`;
  - `cut_reduction - max(control cut reductions) >= 0.02`;
  - Jaccard(reassigned(curvature), reassigned(control)) <= 0.8 for both controls.
- Otherwise `NO_EVIDENCE`; no training.
