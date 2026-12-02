# Issue #534 diagnosis — keep #517's readout, remove its decoder, keep the full code

## Evidence across ten verified generations (same 24,772 rows)
- `#517 gyrocurv2` is the strongest non-Euclidean arm: 2,380 hits, L1/L2/L3 above
  graphm3, `audit_loss 0.04421`. Its readout (`GyroLinear`, signed geodesic on the
  code vector) gives real curvature signal; its `GyroDecoder` is the only loss-local
  suspect: collision 0.0713 → 0.0778 and the 4th slot loses exactly 89 more rows.
- Every arm that put direct motif supervision on the prefix (`#528`, `#533`, `#529`)
  raised `l1_hard_er` to 17.3–17.7, inflated same-prefix buckets and collapsed
  `L3|L2` to 0.62–0.66, losing more than the prefix gains.

## Competing explanations
- **A. The gyro readout is the valuable part; the curved decoder is the damage.**
  Predicts: clean decoder + GyroLinear readout + full-code-only supervision keeps the
  prefix gains of #517 and avoids the +89 collision loss.
- **B. The readout is neutral; #517's gain came from the decoder edit.** Refuted by
  #517's layer decomposition: prefix gains came from the readout, the collision loss
  from the decoder.
- **C. Any curvature is insufficient and the ceiling is graphm3.** The falsifiable
  null of this round.
- **D. The tau scale is the problem.** #517 used a fixed 0.2; this round calibrates
  the per-part RMS once at epoch 500 and freezes it, so no periodic-drift failure
  (#527) can recur.

## Six pre-training questions
1. **Phenomenon:** the best curvature arm loses only at the collision slot, exactly
   where its decoder was edited.
2. **Most likely cause:** A.
3. **Discriminating evidence:** clean decoder + GyroLinear readout has head/codebook
   gradients independent of `recon_loss`; `audit_loss` should approach #517's 0.0442
   while collision stays near graphm3's 0.0713.
4. **Causal path:** `GyroLinear(q1+q2+q3; tau, c)` regresses `Y_M` under the signed
   geodesic distance; tau is a frozen per-part RMS buffer; only `alpha` gets the
   curvature group; no prefix term.
5. **Falsifiable prediction:** if the verified run is ≤2,468, the pure readout
   geometry is at its ceiling and generation eleven closes.
6. **Forbidden:** sweeps, seeds, ablations. One frozen run.

## Numeric safety
`signed_geodesic` keeps the #517 all-real identity (split at u=15) and quartic
spherical compression; c=0 reduces exactly to the linear readout.
