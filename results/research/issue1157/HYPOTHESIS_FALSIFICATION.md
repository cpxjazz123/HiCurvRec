# Issue #1157 core-hypothesis falsification

## Hypothesis

"Freezing the L1 token table (`0/9,922` mismatches) also freezes Stage-3 L1
prefix hits at 11,604."

## Direct counter-evidence

- SID L1 is exactly Phase 1: `0/9,922` mismatches, `stage2_changed=0`.
- L2/L3 codes changed: 5,629 distinct L2 prefixes, 9,176 distinct trigrams,
  `746` duplicate trigrams, `collision=0.075186`.
- Stage-3 L1 hits: `10,410` (`-1,194`); `L2|L1=0.286455` (`-0.035158`);
  `L3|L2=0.796445` (`+0.049393`); full `1,857` (`-279`).

The Stage-3 generator is a joint sequence model; a frozen first-token vocabulary
does not freeze its first-token predictions when the later-token targets and
beam scores change. This is a property of the protocol, not an export rewrite
(`rewritten_from_checkpoint=false`, `differing_items=0`).

## Consequence

The old label is retained only in the immutable #1156 evidence. The #1157
classification is `NEGATIVE_VALID`; no re-run was made.
