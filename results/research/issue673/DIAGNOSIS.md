# Issue #673 diagnosis — m3 2-simplex expert

## Observed phenomenon

The v2 edge kernel reaches 2,301 on m3, below the expert gate S(m3)=2,397 (baseline_ref 2,367; the single 2,468 is disclosure only). The m3 Euclidean `audit_loss` is already 0.0452, so another edge-kernel adjustment is not the missing lever. The m3 motif's distinctive information is the closed triangle (2-simplex face), which pairwise diffusion does not represent.

## Competing explanations

| ID | Explanation | Prediction |
|---|---|---|
| H1 | Pairwise diffusion under-represents closed 2-simplex structure; adding a face channel with λ from training clustering raises m3 above 2,397. | Official ≥ 2,397. |
| H2 | m3's remaining gap is not face structure; the face channel is neutral or harmful. | Official < 2,397. |
| H3 | The face channel is implemented incorrectly or λ=0 does not reproduce the frozen target, so no recall number is attributable to the mechanism. | Any λ=0 array/digest mismatch. |
| H4 | A gain, if any, comes from the face channel's topology rather than a training-protocol or target drift. | Target/identity/source bind one run; same-degree topology test distinguishes. |

H3 is the gate; H1 and H2 are the substantive predictions. No λ tuning: λ is computed once from the training motif graph.

## Six pre-training questions

1. **Problem:** m3 is below the expert gate; edge diffusion appears saturated.
2. **Evidence:** m3 audit loss 0.0452 and v2 at 2,301, while triangles are the motif's defining closure.
3. **Causal path:** triangles become 2-simplices; `H` and face weights add a face random walk to the edge walk; the rank-32 spectral embedding sees closed-face proximity.
4. **Difference from prior:** first use of 2-simplex faces on m3; no change to the edge target, model, or Stage3 protocol.
5. **Metric:** Stage3 `test_R@10`; ≥2,397 passes.
6. **Knowledge if it fails:** whether m3's ceiling is information-limited rather than edge-kernel-limited; next m3 expert, not another motif.

## Boundary

λ=0 must be bit-identical to `graphm3.build_arrays`; empty faces must return the edge target; no test-tuned λ; single run only.
