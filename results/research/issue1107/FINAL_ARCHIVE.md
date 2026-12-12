# 5/5 campaign final archive (Issue #1107)

## Termination

The 5/5 curvature/graph-supervision campaign is terminated.  The last proposed
mechanism (`K_ij=exp(-||c_i-c_j||_1)`, `W'=W⊙K`) was rejected in #1106 as a
structural variant of the permanently stopped edge-weight family.

## Final 5/5 table

| motif | Phase 1 full | latest full | delta vs Phase 1 | status |
|---|---:|---:|---:|---|
| m3 | 1,778 | 1,778 | — | not run |
| ffl | 1,769 | 1,769 | — | not run |
| wedge | 1,981 | 1,981 | — | not run |
| m4 | 2,021 | 1,957 (m4-v2) | −64 | negative |
| recip | 2,136 | 1,888 (v39) | −248 | negative |

**5/5 not achieved; valid positives = 0/5.**

## Invalidated directions

| direction | evidence | status |
|---|---|---|
| edge-weight family (scalar/4D/learned) | #1099 stop; #1106 4D design rejected | invalid |
| codebook capacity (512) | #1103 review; protocol fixed 256/256/256 | invalid |
| pure graph construction (`A=B+Bᵀ`) | #1105 curvature self-check failure | invalid |
| v36 2,142 (+6) | codebook-bias reference | not a valid positive |

## Rules for any restart

1. New work must be a **different high-level hypothesis**, not edge-weight,
   capacity, pure graph construction, L1 prior/L3 bias/residual, or a parameter
   variant.
2. Pre-register first, run first-stage implementation and white-box review,
   then authorize any Stage2/Stage3.
3. Codebooks remain fixed at 256/256/256.
4. No Stage2/SID/Stage3/Stage4/R2 was run for this archive issue; no code was
   changed.
