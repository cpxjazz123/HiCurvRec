# Issue #490 contract — fragmentation-gated coordinate distillation (`graphgate`)

## Mechanism

Candidate `stage2_RQ-VAE/TIGER_2018_graphgate_rq` keeps the frozen #378 32-d
diffusion coordinate target, the linear readout and the `0 → 0.02` ramp, and
changes only the **reduction** of the Huber loss: every item carries a static
sample weight from its 1-hop fragmentation role (frozen #482 target).

$$g(v)=\operatorname{clip}\!\left(\frac{\sigma(-\alpha\,y_{\text{frag}}(v))}
{\operatorname{mean}_{u\in M}\sigma(-\alpha\,y_{\text{frag}}(u))},0.25,2.0\right),
\qquad \alpha=0.5,$$

$$\mathcal{L}_{\text{coord}}=w(\text{epoch})\,
\frac{\sum_{v\in M}g(v)\,\mathrm{Huber}_{1.0}(\hat y_v,y_v)}
{\sum_{v\in M}g(v)}.$$

`M` is the #378 coordinate mask (`degree > 0`).  The 40 nodes with `degree < 2`
carry the neutral weight `1.0`; the 9 isolated ones are masked by the target.
The mean of `g` over the 9,882 fragmentation-valid nodes is exactly `1.0`
(verified at build and load time; the clip does not bite on this graph —
`g ∈ [0.366, 1.640]`).  At `alpha = 0`, `g ≡ 1` and the loss is the baseline's.

## Target / gate identity

- Coordinate target: unchanged `results/research/issue378/graph_coords.npz`,
  sha256 `a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef`,
  digest `3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c`,
  rule `curvature_gain.graph_diffusion.v1`.
- Gate: `results/research/issue490/gate_weights.npz`,
  sha256 `bac8b8debb5530a9e848dac7193d2219ee1fc11611dc57afb59667e1ef1146cd`,
  digest `8140c14917ad170e70da596189b9dd23ee28d80741bdf540d524593c896fce26`,
  computed from `results/research/issue482/egofrag_target.npz`
  (`0c83fcce…`).  Degree correlation after standardisation:
  Pearson `0.012797`, Spearman `0.048397` (both `<0.05`).

## Root cause targeted

#482 and #485 show that structural supervision routed into *codebook identity*
loses recall.  #490 tests the complementary route: leave the target, readout,
STE vector and codebooks untouched, and use the structural role only to
**re-weight** which items steer the encoder.  If the previous losses were caused
by bridge noise pulling the encoder, down-weighting high-fragmentation items
should help without any allocation side effect.

## Causal path and falsifiable predictions

- Prediction: `test_R@10` exceeds the content baseline `base_rq`
  (`0.08449055385112224`); the stronger claim is exceeding R2 163
  (`0.10293880187308252`).
- Null: the gate only reweights a term that already averaged over all items, so
  the paired difference against the frozen GraphCoord run is zero.
- Wiring: the weighted mean must equal the unweighted mean at `alpha = 0`
  (unit test) and the gate must keep the valid mean at one (load check).
- Non-popularity: `|Pearson(g, log(1+d))| < 0.05` and `|Spearman(g, d)| < 0.05`;
  a same-degree control (4-ring neighbourhood vs two separated edges) gives the
  ring the higher weight.

## Paper / reference comparison

| module | source specification | reference implementation | this project |
|---|---|---|---|
| fragmentation role | #482 frozen target | independent `connected_components` in the test | loaded from the frozen npz |
| logistic gate | issue #490 §2.2 | closed form in `graphgate.gating_weights` | same |
| weighted Huber | issue #490 §2.3 | unweighted `graph_coordinate_loss` at unit weights | `weighted_coordinate_loss` |

## Boundaries

- `FROZEN`: candidate tree, tests and issue evidence only.
- Frozen inputs as above; no valid/test behaviour, no curvature, no `beh` pairs.
- One formal run, seed 42, no ablation, no multi-seed (§19g).
