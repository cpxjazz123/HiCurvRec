# Issue #537 diagnosis — curvature belongs in the latent generator, not the readout

## Evidence across twelve verified generations
- `#517 gyrocurv2` (2,380) is the only curvature arm that beats graphm3 at every
  prefix level (L1 +59, L2 +175, L3 +1); its damage is concentrated in the bent
  decoder (collision 0.0713 → 0.0778, 4th-code +89).
- `#534 gyroclean` removed the decoder damage (4th-code 776 vs 857) but put the
  curvature in the readout; the codebook then absorbed less structure and every
  level dropped (2,251).
- `#536 ricciflow` reweighted the target geometry; it improved L2/L3 but cost 1,145
  L1 first failures (2,279).
- The prefix-supervision line (`#523/#528/#529/#533`) and the curved-VQ line
  (`#507/#511/#525/#527`) all broke Sinkhorn balance or L1.

## Competing explanations
- **A. The curvature must act on the latent `z` generator while the quantiser,
  decoder and readout stay Euclidean.** This is the only placement never tested.
  Predicts `#517`-level prefix gains without its collision loss.
- **B. Any placement of curvature inside the encoder destabilises the codebook.**
  The falsifiable null.
- **C. The readout was the wrong place (already shown by #534).** Not sufficient by
  itself.

## Six pre-training questions
1. **Phenomenon:** the best curvature arm wins at every prefix level but loses only
   at the 4th code; removing the decoder loss also removed the prefix gains.
2. **Most likely cause:** A.
3. **Discriminating evidence:** `encoder(128→32)` becomes `GyroLinear`; `RQLayer`,
   decoder, linear head and full-code Huber untouched; Stage3 should recover the
   `#517` prefix profile with collision near 0.0713.
4. **Causal path:** `h -> GyroLinear_{c}(h/tau) -> z -> RQLayer -> q -> linear -> Y_M`.
5. **Falsifiable prediction:** > 2,468 hits if A holds; ≤ 2,468 closes generation 13.
6. **Forbidden:** sweeps, seeds, ablations, hand-set curvature signs. One run.

## Numeric safety
Reuses the #517 `signed_geodesic` (exact hyperbolic identity split at u=15, quartic
spherical compression, Taylor Euclidean window); `c=0` and cold start are the exact
`F.linear` path; `tau` is a frozen per-part RMS buffer.
