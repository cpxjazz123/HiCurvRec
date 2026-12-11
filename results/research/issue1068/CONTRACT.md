# Issue #1068 contract - v29 discriminative-preserving L3 calibration

## Frozen base

- v28 tree at commit `c8a81b2051`; v26 L1/L2 path and Phase-1 target
  `results/research/issue956/graphrecip_k64_base_coords.npz` (`e0bb9189...`).
- L1/L2 are immutable; `strength=0` returns the base tokens bitwise.

## Candidate set

Same as v28: inside each `(L1,L2)` bucket, choose the L3 code with the nearest
Phase-1 target centroid to the item's graph-neighbour context, with a
`strength * current_distance` improvement margin. v28 yields 264 proposals.

## Discriminative budget

For each proposal, deterministic order is `(-improvement, item_index)`.
A switch is accepted only if both hold:

1. global trigram collision after the switch
   `1 - unique_trigrams / 9922 <= 0.04585768998185846`
   (the v26/Phase-1 budget; never worse);
2. no trigram count exceeds the **base SID maximum** (`13` for v26), so the
   remap cannot concentrate a trigram beyond the uncalibrated table.

Accepted tokens change L3 only; rejected tokens keep the base L3 value.
</EOF
cat > results/research/issue1068/DIAGNOSIS.md <<'EOF'
# Diagnosis - why v28 failed and what v29 changes

v28 produced 264 L3 switches; collision rose 0.0459 -> 0.0667 and Stage3 full
fell to 1,775 (v26 2,072; Phase 1 2,136). The L1/L2 prefixes were bitwise v26,
so the damage was not a different L2 table: the unconstrained L3 remap merged
rare trigrams and made the joint SID less discriminative for the T5 beam.
v29 keeps the same candidate proposals but uses a global collision ceiling and a
per-trigram frequency ceiling. On the v26 SID it accepts 55/264, keeps collision
exactly 0.04585768998185846, and never exceeds the base trigram maximum 13.
