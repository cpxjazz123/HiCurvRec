# Issue #536 diagnosis — the target geometry, not the readout, is the remaining source

## Evidence after eleven verified generations
- Every arm from 1–7 that bent the backbone/decoder/codebook lost to the Euclidean
  baseline (`#517` best at 2,380 vs graphm3 2,468) because it damaged codebook capacity
  and the L3 Sinkhorn balance.
- Every arm from 8–10 that put direct supervision on the prefix (`#528`, `#533`, `#529`)
  raised `l1_hard_er` to 17.3–17.7 and collapsed `L3|L2` to 0.62–0.66.
- `#534` kept the clean backbone + linear head and only changed the readout to a
  nonlinear Gyro-Linear; it got the lowest `audit_loss` (0.04346) yet lost 217 hits,
  because the nonlinear head absorbed curvature freedom instead of the codebook.

All eleven generations share one frozen artifact: `#488 motif_tri_coords.npz`, built by
a purely Euclidean diffusion `S + 0.5 S^2` of the **raw triangle adjacency**.  In that
adjacency, edge weight correlates strongly with local closure: dense positive-curvature
clique edges carry large weights (positive-curvature over-smoothing and heavy tails —
median 0.14–0.41 vs RMS 2.83), while low-closure negative-curvature bridges are squeezed.

## Competing explanations
- **A. The source target's curvature bias is the remaining loss channel.** Predicts the
  same Euclidean backbone + linear head transfers better once the diffusion operator is
  reweighted by a parameter-free Forman-Ricci flow; the fitted `gamma*` must be nonzero
  and reduce the heavy-tail ratio.
- **B. The 3-level discrete code channel cannot carry more than graphm3.** The
  falsifiable null of this round.
- **C. Any curvature reweighting destroys the coordinate subspace.** Checked directly by
  the principal-angle cosine between the Ricci-flow and #488 coordinate spaces.
- **D. Hand-set curvature sign/step is the problem.** Removed by construction: `gamma*`
  is the closed-form zero-covariance regression slope, capped by `1.5 tanh(.; /1.5)`.

## Six pre-training questions
1. **Phenomenon:** graphm3 saturates at 2,468 with a Euclidean target that over-weights
   closed positive-curvature edges.
2. **Most likely cause:** A.
3. **Discriminating evidence:** `gamma* != 0` with the sign predicted by the motif,
   reduced `RMS/median` per block, and Stage3 improvement **without** touching the
   backbone, head or supervision.
4. **Causal path:** `A_M -> kappa_M -> gamma* -> W_M -> S_kappa -> S+0.5S^2 -> SVD ->
   coords -> linear head on q1+q2+q3`.
5. **Falsifiable prediction:** > 2,468 hits if A holds; <= 2,468 closes generation 12.
6. **Forbidden:** sweeps, seeds, ablations, hard-coded curvature signs. One frozen run.

## Numeric safety
`|gamma* kappa| <= 3`, multiplier in `[e^-3, e^3]`; support and coverage are exactly
preserved; `gamma*=0` reproduces the #488 pipeline bit-for-bit.
